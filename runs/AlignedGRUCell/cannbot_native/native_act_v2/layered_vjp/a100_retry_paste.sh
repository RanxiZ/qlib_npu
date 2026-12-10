bash <<'GRU_LAYERED_RETRY'
set -euo pipefail
echo GRU_LAYERED_VJP_BEGIN
trap 'printf "GRU_LAYERED_VJP_END status=%s\n" "$?"' EXIT
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=20261123
old=/tmp/gru_layered_vjp.Vp8Ap4
work=$(mktemp -d /tmp/gru_layered_vjp_retry.XXXXXX)
echo "local=$work"
cd /home/h60072769/qlib/examples
python3 - "$old" "$work" "$uuid" <<'PY'
import hashlib, json, subprocess, sys, xml.etree.ElementTree as ET
from pathlib import Path
old, work = map(Path,sys.argv[1:3])
uuid = sys.argv[3]
src = (old/"probe.py").read_bytes()
wrong = b'src=params[f"{key}_l{I}"]'
right = b'src=params[f"{key}_l{i}"]'
assert src.count(wrong) == 1, "Expected exactly one reported typo"
fixed = src.replace(wrong,right)
anchor = (old/"anchor.json").read_bytes()
assert hashlib.sha256(fixed).hexdigest() == "00ba1751d03f2a9e6e215785d2f934580da449ba4a621c2c012e19f6fe6554ce", "Different from the frozen Python payload"
assert hashlib.sha256(anchor).hexdigest() == "6668adc4247762b54f49b7d9ce0a00238dc2b2a9a1102d39f01a8dc8a2ba7ad9", "A100 archive anchor mismatch"
compile(fixed,"probe.py","exec")
for name,data in (("probe.py",fixed),("anchor.json",anchor)):
    (work/name).write_bytes(data)
gpu, = ET.fromstring(subprocess.check_output(["nvidia-smi","-q","-x","-i",uuid], timeout=15)).findall("gpu")
records=gpu.find("processes")
assert records is not None, "GPU process inventory unavailable"
pids=[p.findtext("pid") for p in records.findall("process_info")]
util=int(gpu.findtext("utilization/gpu_util").split()[0])
print("RESULT precheck",json.dumps(dict(uuid=gpu.findtext("uuid"),pids=pids,util=util)),flush=True)
assert gpu.findtext("uuid")==uuid and not pids and not util, "GPU busy or identity mismatch"
PY
timeout --signal=TERM --kill-after=5s 180s python3 -u "$work/probe.py" "$work" "$work/anchor.json" 2>&1 | tee "$work/receipt.log"
GRU_LAYERED_RETRY
