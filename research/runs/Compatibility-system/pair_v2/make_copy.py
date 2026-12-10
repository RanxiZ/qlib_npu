"""Render a self-contained source-only A100 paste entry with compact receipts."""
import base64
import ast
import hashlib
from pathlib import Path
import zlib

here = Path(__file__).resolve().parent
core = ast.parse((here.parent/'native_pair.py').read_text())
entry = ast.parse((here/'pair_entry.py').read_text())


class A100Only(ast.NodeTransformer):
    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test in ('A100','core.A100','not core.A100'):
            branches = node.orelse if test.startswith('not ') else node.body
            return [self.visit(statement) for statement in branches]
        return self.generic_visit(node)


used = {'sha','finger','common_operands','execute','pack','Done','main'}
selected = [
    node for node in core.body
    if getattr(node,'name',None) in used
    or isinstance(node,ast.Assign) and ast.unparse(node.targets[0]) in {'CASES','NAMES','INITIAL','BATCH'}
]
selected += [next(node for node in entry.body if getattr(node,'name',None)=='run')]
for node in selected:
    if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
        node.body = [stmt for stmt in node.body if not (
            isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Constant)
            and isinstance(stmt.value.value,str)
        )]
selected = A100Only().visit(ast.Module(body=selected,type_ignores=[]))
source = '''from copy import deepcopy
import hashlib, json, os, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from qlib.contrib.model import pytorch_alstm_ts as mod
core=sys.modules[__name__]
assert os.environ.get('MODEL_DEVICE_QUEUE_OWNER') == 'ALSTM'
''' + ast.unparse(ast.fix_missing_locations(selected)) + '''
try:
    main()
except Done:
    print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE',flush=True)
else:
    raise RuntimeError('First batch boundary missing')
'''
compile(source,'a100_reference.py','exec')
(here/'a100_reference.py').write_text(source)
payload = zlib.compress(source.encode(),9)
encoded = base64.b64encode(payload).decode()
digest = hashlib.sha256(payload).hexdigest()
script = r'''bash <<'ALSTM_A100'
set -euo pipefail
echo 'A100_COPY_BEGIN ALSTM_NATIVE_PAIR_V2'
trap 'echo "A100_COPY_END ALSTM_NATIVE_PAIR_V2 status=$?"' EXIT
queue=/workspace/.model_device_queue/v1/run.py
test -r "$queue" || { echo 'BLOCKED_SHARED_FIFO_NOT_DEPLOYED'; exit 2; }
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" | sha256sum -c
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 ALSTM_PAIR_SIDE=a100
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
d=$(mktemp -d /tmp/alstm_native_pair_v2.XXXXXX)
cd "$d"
/usr/bin/python - <<'PY_SOURCE'
import base64, hashlib, zlib
from pathlib import Path
blob = base64.b64decode("__PAYLOAD__", validate=True)
assert hashlib.sha256(blob).hexdigest() == "__DIGEST__"
Path("a100_reference.py").write_bytes(zlib.decompress(blob))
PY_SOURCE
/usr/bin/python "$queue" --kind gpu --index 2 --inspect
if ! /usr/bin/python "$queue" --kind gpu --index 2 --model ALSTM --task ALSTM-native-pair-v2 --task-seconds 120 -- /usr/bin/python -u "$d/a100_reference.py" > "$d/run.log" 2>&1; then
  tail -8 "$d/run.log" | cut -c1-500
  exit 3
fi
/usr/bin/python - "$d/run.log" <<'PY_RECEIPT'
import base64, hashlib, json, sys, zlib
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
assert "ALSTM_NATIVE_PAIR_DONE_NO_UPDATE" in lines
rows = [json.loads(s.split(" ",1)[1]) for s in lines if s.startswith("ALSTM_NATIVE_PAIR ")]
assert [(r["layer"],r["step"]) for r in rows] == [(0,1),(1,19)]
for s in lines:
    if s.startswith("{"):
        event=json.loads(s)
        if event.get("event") in ("lease_acquired","task_exit","lease_released"):
            print(s)
raw=json.dumps(rows,separators=(",",":")).encode()
print("PAIR_ZLIB",hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode())
PY_RECEIPT
ALSTM_A100
'''
(here/'a100_copy.sh').write_text(script.replace('__PAYLOAD__',encoded).replace('__DIGEST__',digest))
