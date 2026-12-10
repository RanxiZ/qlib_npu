bash <<'ALSTM_A100_SEQUENCE'
set -euo pipefail
echo ALSTM_CUDNN_SEQUENCE_BEGIN
trap 'printf "ALSTM_CUDNN_SEQUENCE_END status=%s\n" "$?"' EXIT
uuid=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
work=$(mktemp -d /tmp/alstm_cudnn_sequence.XXXXXX)
echo "LOCAL $work"
base64 -d > "$work/probe.z" <<'ALSTM_SOURCE'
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
lDMdMUCY/D+H5Sgb
ALSTM_SOURCE
/usr/bin/python -c 'import pathlib,sys,zlib; p=pathlib.Path(sys.argv[1]); (p/"probe.py").write_bytes(zlib.decompress((p/"probe.z").read_bytes()))' "$work"
printf '%s  %s\n' 5fdaa62937f6ee1ef08a534f712ccbf6701f5305fd6983c26bd9d632bd7c1ef9 "$work/probe.py" | sha256sum -c
cd "$work"
echo 'RUN_MODE direct_gpu2'
set +e
/usr/bin/python -u - "$uuid" "$work" <<'ALSTM_DIRECT'
import subprocess as sp
import sys
import time
from pathlib import Path

uuid, work = sys.argv[1:]
work = Path(work)
def query(option):
    return sp.check_output(["nvidia-smi", "-i", uuid, option, "--format=csv,noheader,nounits"],
                           text=True, timeout=5).strip()

def pids():
    return {int(pid) for pid in query("--query-compute-apps=pid").splitlines() if pid.strip()}

inventory = query("--query-gpu=uuid,utilization.gpu,memory.used")
owners = pids()
print("GPU2_PREFLIGHT", inventory, "pids", sorted(owners))
if owners or inventory.split(",")[1].strip() != "0":
    raise SystemExit("GPU 2 is busy")
with (work / "receipt.log").open("w") as log:
    deadline = time.monotonic() + 180
    child = sp.Popen([sys.executable, "-u", str(work / "probe.py"), str(work)], stdout=log, stderr=sp.STDOUT)
    try:
        last_seen = None
        while True:
            visible = pids()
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
status=$?
grep -E '^RESULT (identity|sha|compare|time|decomposed_reduction|input_dispatch|native_kernel_families|complete) ' "$work/receipt.log" || true
if (( status != 0 )) && [[ -f "$work/receipt.log" ]]; then tail -12 "$work/receipt.log"; fi
exit "$status"
ALSTM_A100_SEQUENCE
