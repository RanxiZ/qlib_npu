bash <<'ALSTM_A100'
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
blob = base64.b64decode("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", validate=True)
assert hashlib.sha256(blob).hexdigest() == "8e898acebe594d6dbf6611f5079f98eba9d32575b8f7bcfdfe1bb7c62f95bd05"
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
