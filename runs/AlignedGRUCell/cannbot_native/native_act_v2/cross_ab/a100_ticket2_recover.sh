bash -s -- "${GRU_QUEUE_RECOVERY:-check}" <<'GRU_QUEUE_RECOVERY_SCRIPT'
set -euo pipefail
python3 - "$1" <<'PY'
import fcntl
import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path

mode = sys.argv[1]
if mode not in ("check", "apply"):
    raise SystemExit("GRU_QUEUE_RECOVERY must be check or apply")
queue = Path("/workspace/.model_device_queue/v1/run.py")
expected_sha = "cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3"
if hashlib.sha256(queue.read_bytes()).hexdigest() != expected_sha:
    raise SystemExit("Queue source SHA differs; stop and ask the maintainer.")
helpers = runpy.run_path(str(queue))
uuid = "GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c"
root = queue.parent / f"gpu-{uuid}"
active = root / "active.json"
expected = dict(ticket=2, pid=629834, started_proc="179085086", model="GRU", task="cudnn-sequence-abc")

def verify():
    try:
        owner = json.loads(active.read_text())
    except FileNotFoundError:
        print("active.json absent; no recovery needed.")
        return False
    if owner != expected:
        raise SystemExit(f"Active owner changed; stop: {owner}")
    fields = helpers["proc_fields"](expected["pid"])
    current_start = fields[19] if fields is not None else None
    if current_start == expected["started_proc"]:
        raise SystemExit(f"Original queue process still exists: PID {expected['pid']}, state {fields[0]}")
    gpu = helpers["gpu_state"](5)
    print(json.dumps(dict(owner=owner, current_start=current_start, gpu=gpu), ensure_ascii=False))
    if gpu["physical"] != uuid or not helpers["idle"](gpu):
        raise SystemExit("GPU identity or idle check failed; stop.")
    return True

if mode == "check":
    if verify():
        print("Read-only checks pass, provided this is the queue owner's host PID namespace.")
else:
    # Follow the queue's lock ordering on the same existing lock files.
    with (root / "device.lock").open("r+") as device, (root / "queue.lock").open("r+") as meta:
        fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(meta, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify():
            archive = Path(tempfile.mkdtemp(prefix="operator-recovery-ticket-2-", dir=root)) / active.name
            active.rename(archive)
            print(f"Archived stale lease: {archive}")
PY
GRU_QUEUE_RECOVERY_SCRIPT
