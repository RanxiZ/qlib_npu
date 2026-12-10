bash -s -- "${GRU_QUEUE_RECOVERY:-check}" <<'GRU_RECOVER_RESUME'
set -euo pipefail
echo GRU_CUDNN_SEQUENCE_BEGIN
trap 'printf "GRU_CUDNN_SEQUENCE_END status=%s\n" "$?"' EXIT
queue=/workspace/.model_device_queue/v1/run.py
work=/tmp/gru_cudnn_sequence.DE6UgG
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" 3b43e22b6166c9e0afdb6e18125b7530b58389c583df5736b298f7a34abc469a "$work/probe.py" | sha256sum -c -
[[ ! -e "$work/receipt.log" && ! -e "$work/A_trace.json" ]] || { echo '已有续跑记录，请先核对结果。' >&2; exit 78; }
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
cd /home/h60072769/qlib/examples
python3 - "$1" "$queue" "$uuid" <<'PY'
import fcntl, json, runpy, sys, tempfile
from pathlib import Path

mode, queue, uuid = sys.argv[1:]
if mode not in ("check", "apply"):
    raise SystemExit("GRU_QUEUE_RECOVERY must be check or apply.")
q = runpy.run_path(queue)
root = Path(queue).parent / f"gpu-{uuid}"
active = root / "active.json"
expected = dict(ticket=2, pid=629834, started_proc="179085086", model="GRU", task="cudnn-sequence-abc")

def verify():
    owner = json.loads(active.read_text()) if active.exists() else None
    if owner is not None and owner != expected:
        raise SystemExit(f"Active owner changed: {owner}")
    fields = q["proc_fields"](expected["pid"])
    start = fields[19] if fields is not None else None
    if start == expected["started_proc"]:
        raise SystemExit("Original PID is still present.")
    gpu = q["gpu_state"](5)
    print(json.dumps(dict(owner=owner, current_start=start, gpu=gpu)))
    if gpu["physical"] != uuid or not q["idle"](gpu):
        raise SystemExit("GPU identity or idle check failed.")
    return owner

if mode == "check":
    verify()
    print("READ_ONLY_OK; requires the original queue PID namespace.")
else:
    with (root / "device.lock").open("r+") as device, (root / "queue.lock").open("r+") as meta:
        fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(meta, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify():
            archive = Path(tempfile.mkdtemp(prefix="operator-recovery-ticket-2-", dir=root)) / active.name
            active.rename(archive)
            print(f"Archived stale lease: {archive}")
PY
[[ "$1" == apply ]] || exit 0
snapshot=$(python3 "$queue" --kind gpu --index 5 --inspect)
printf '%s\n' "$snapshot"
printf '%s\n' "$snapshot" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(any(r and r["ticket"]==2 and r["pid"]==629834 for r in [s["active"],*s["queue"]]))'
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=20261123
(set -o noclobber; : > "$work/receipt.log")
python3 "$queue" --kind gpu --index 5 --model GRU --task cudnn-sequence-abc --task-seconds 180 -- python3 -u "$work/probe.py" "$work" 2>&1 | tee -a "$work/receipt.log"
GRU_RECOVER_RESUME
