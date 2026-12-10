bash <<'ALSTM_STEP0'
set -euo pipefail
echo ALSTM_CUDNN_LAYERED_BEGIN
trap 'printf "ALSTM_CUDNN_LAYERED_END status=%s\n" "$?"' EXIT
uuid=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
work=$(mktemp -d /tmp/alstm_cudnn_layered.XXXXXX)
echo "LOCAL $work"
base64 -d > "$work/packed.z" <<'ALSTM_PAYLOAD'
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
Hvw19/zxLJlO/UUaRYEfzT0cFQY6uf//sbKHdw==
ALSTM_PAYLOAD
printf '%s  %s\n' f217e817934b185ba88864b0262cc3d0ff7ff58621fc0e74535e8b8c9a67fea9 "$work/packed.z" | sha256sum -c
/usr/bin/python - "$work" <<'ALSTM_UNPACK'
import json, sys, zlib
from pathlib import Path
p = Path(sys.argv[1])
files = json.loads(zlib.decompress((p / "packed.z").read_bytes()))
assert set(files) == {"probe.py", "probe_step0.py", "probe_layered.py", "expected.json"}
for name, code in files.items():
    (p / name).write_text(code)
ALSTM_UNPACK
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export CUDNN_LOGLEVEL_DBG=3 CUDNN_LOGDEST_DBG="$work/cudnn_api.log"
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
cd "$work"
echo 'RUN_MODE direct_gpu2'
rc=0
/usr/bin/python -u - "$uuid" "$work" <<'ALSTM_DIRECT' || rc=$?
import subprocess as sp
import sys
import time
from pathlib import Path

uuid, work = sys.argv[1:]
work = Path(work)
def query(option, budget=5):
    return sp.check_output(["nvidia-smi", "-i", uuid, option, "--format=csv,noheader,nounits"],
                           text=True, timeout=budget).strip()

def pids(budget=5):
    return {int(pid) for pid in query("--query-compute-apps=pid", budget).splitlines() if pid.strip()}

inventory = query("--query-gpu=uuid,utilization.gpu,memory.used")
owners = pids()
print("GPU2_PREFLIGHT", inventory, "pids", sorted(owners))
if owners or inventory.split(",")[1].strip() != "0":
    raise SystemExit("GPU 2 is busy")
with (work / "receipt.log").open("w") as log:
    deadline = time.monotonic() + 180
    child = sp.Popen([sys.executable, "-u", str(work / "probe_layered.py"), str(work)], stdout=log, stderr=sp.STDOUT)
    try:
        last_seen = None
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                child.kill()
                child.wait()
                raise SystemExit(124)
            try:
                visible = pids(min(5, left))
            except sp.TimeoutExpired:
                if deadline - time.monotonic() <= 0:
                    child.kill()
                    child.wait()
                    raise SystemExit(124)
                print("GPU2_PROCESS_CHECK_TIMEOUT")
                raise SystemExit(125)
            if visible != last_seen:
                print("GPU2_COMPUTE_PIDS", sorted(visible), "local_child_pid", child.pid)
                last_seen = visible
            # NVML can report a host PID while Popen reports a container PID.
            # With the GPU reserved and an empty preflight, a single PID is expected.
            if len(visible) > 1:
                print("GPU2_MULTIPLE_COMPUTE_PIDS", sorted(visible))
                raise SystemExit(125)
            left = deadline - time.monotonic()
            if left <= 0:
                child.kill()
                child.wait()
                raise SystemExit(124)
            try:
                raise SystemExit(child.wait(timeout=min(2, left)))
            except sp.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except sp.TimeoutExpired:
                child.kill()
                child.wait()
ALSTM_DIRECT
if [[ -f "$work/receipt.log" ]]; then grep -E '^RESULT ' "$work/receipt.log" || true; fi
if ((rc)) && [[ -f "$work/receipt.log" ]]; then tail -12 "$work/receipt.log"; fi
exit "$rc"
ALSTM_STEP0
