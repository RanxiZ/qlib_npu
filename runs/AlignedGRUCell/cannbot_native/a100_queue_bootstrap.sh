#!/usr/bin/env bash
# A100 source-only bundle. The queue stores its state beside the shared entrypoint.
bash -s -- "$@" <<'A100_QUEUE_BOOTSTRAP'
set -euo pipefail
mode=${1:---inspect}
if [[ "$#" -gt 1 || ( "$mode" != --inspect && "$mode" != --probe ) ]]; then
  echo "Usage: bash a100_queue_bootstrap.sh [--inspect|--probe]" >&2
  exit 64
fi
work=$(mktemp -d)
staged=
cleanup() {
  rc=$?
  if [[ -n "$staged" ]]; then rm -f -- "$staged" || true; fi
  rm -rf -- "$work" || true
  printf 'GRU_A100_QUEUE_END status=%s\n' "$rc"
}
trap cleanup EXIT
echo GRU_A100_QUEUE_BEGIN
[[ $(uname -s) == Linux && -r /proc/self/stat ]] || { echo "需要 A100 原机 Linux PID 命名空间" >&2; exit 78; }
gpu=5
expected_gpu=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
actual_gpu=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$actual_gpu" == "$expected_gpu" ]] || { printf 'GPU %s UUID mismatch: %s\n' "$gpu" "$actual_gpu" >&2; exit 78; }
config=/home/h60072769/qlib/examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml
printf 'GRU_CONFIG path=%s readable=%s used=no\n' "$config" "$(test -r "$config" && echo yes || echo no)"
cat > "$work/run.py" <<'SHARED_QUEUE_SOURCE'
#!/usr/bin/env python3
"""Cooperative host-wide FIFO lease. All device launches use this entrypoint."""
import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLL = 30


def log(event, **data):
    print(json.dumps(dict(event=event, utc=datetime.now(timezone.utc).isoformat(), **data)), flush=True)


@contextlib.contextmanager
def locked(path, nonblocking=False):
    with path.open("a+") as handle:
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.flock(handle, flags)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def proc_fields(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=15).stdout


def npu_state(index):
    raw = command("npu-smi", "info")
    lines = raw.splitlines()
    header = re.compile(rf"^\|\s*{index}\s*\|\s*Ascend\S*\s*\|\s*(\w+)\s*\|")
    matches = []
    for i, line in enumerate(lines[:-1]):
        if found := header.search(line):
            fields = lines[i+1].split("|")
            bdf, = [j for j, field in enumerate(fields)
                    if re.fullmatch(r"\s*\d{4}:\w{2}:\w{2}\.\d\s*", field)]
            numbers = [int(x) for x in re.findall(r"\d+", fields[bdf+1])]
            assert len(numbers) == 5, lines[i+1]
            matches.append((found[1], fields[bdf].strip(), *numbers))
    assert len(matches) == 1, "NPU physical table ambiguous"
    health, bus, util, _, _, used, total = matches[0]
    assert "Process id" in raw and "Process memory" in raw
    process_table = raw.split("Process id", 1)[1]
    pids = [int(m[1]) for m in re.finditer(rf"(?m)^\|\s*{index}\s*\|\s*(\d+)\s*\|", process_table)]
    assert pids or "No running processes found" in process_table or re.search(
        r"(?m)^\|\s*\d+\s*\|\s*\d+\s*\|", process_table), "Unknown NPU process table"
    return dict(physical=bus, health=health, util_percent=util, used_mib=used, total_mib=total, pids=pids)


def gpu_state(index):
    gpu, = ET.fromstring(command("nvidia-smi", "-q", "-x", "-i", str(index))).findall("gpu")
    def number(path):
        return int(gpu.findtext(path).split()[0])
    return dict(physical=gpu.findtext("uuid"), health="reported",
                util_percent=number("utilization/gpu_util"),
                used_mib=number("fb_memory_usage/used"), total_mib=number("fb_memory_usage/total"),
                pids=[int(p.findtext("pid")) for p in gpu.findall("processes/process_info")])


def idle(s):
    return s["health"] in {"OK", "reported"} and not s["pids"] and s["util_percent"] == 0


def record(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


def task(args, snapshot):
    s = snapshot()
    while not idle(s):
        log("prelaunch_wait", inventory=s)
        time.sleep(POLL)
        s = snapshot()
    log("device_start", inventory=s, command_name=Path(args.cmd[0]).name)
    start = time.monotonic()
    child = subprocess.Popen(args.cmd, start_new_session=True,
                             env=dict(os.environ, MODEL_DEVICE_QUEUE_OWNER=args.model))
    tainted = False
    timed_out = False
    def stop_own():
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    try:
        while child.poll() is None:
            remaining = args.task_seconds - (time.monotonic()-start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(POLL, remaining))
            except subprocess.TimeoutExpired:
                s = snapshot()
                external = [pid for pid in s["pids"]
                            if (fields := proc_fields(pid)) is not None and int(fields[2]) != child.pid]
                unknown = [pid for pid in s["pids"] if proc_fields(pid) is None]
                log("device_in_run", task_pid=child.pid, inventory=s, external_pids=external, unknown_pids=unknown)
                if external or unknown or s["health"] not in {"OK", "reported"}:
                    tainted = True
                    log("contention_or_health_failure", external_pids=external, unknown_pids=unknown)
                    stop_own()
    finally:
        stop_own()
        log("task_exit", code=child.returncode, task_seconds=time.monotonic()-start,
            tainted=tainted, timed_out=timed_out)
        # Keep the lease through device cleanup. Never signal another group.
        while True:
            s = snapshot()
            log("release_check", inventory=s)
            if idle(s):
                break
            time.sleep(POLL)
    return 124 if timed_out else 125 if tainted else child.returncode


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--kind", choices=("npu", "gpu"), required=True)
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--model", choices=("GRU", "ALSTM", "Transformer", "TCN"))
    cli.add_argument("--task", default="")
    cli.add_argument("--task-seconds", type=float)
    cli.add_argument("--inspect", action="store_true")
    cli.add_argument("cmd", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    assert args.index >= 0
    probe = lambda: (npu_state if args.kind == "npu" else gpu_state)(args.index)
    identity = probe()["physical"]
    path = ROOT / f"{args.kind}-{identity.replace(':', '_')}"
    tickets = path / "tickets"
    active = path / "active.json"
    if args.inspect:
        log("inspect", root=str(path), inventory=probe(),
            active=json.loads(active.read_text()) if active.exists() else None,
            queue=[json.loads(p.read_text()) for p in sorted(tickets.glob("*.json"))])
        return 0
    assert args.model and args.task and args.task_seconds is not None and args.task_seconds > 0
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    assert args.cmd
    def snapshot():
        s = probe()
        if s["physical"] != identity:
            raise RuntimeError("Device identity changed")
        return s
    tickets.mkdir(parents=True, exist_ok=True)
    meta = path / "queue.lock"
    started = time.monotonic()
    info = dict(pid=os.getpid(), started_proc=proc_fields(os.getpid())[19], model=args.model, task=args.task)
    with locked(meta):
        seq = path / "sequence"
        number = int(seq.read_text()) + 1 if seq.exists() else 1
        record(seq, number)
        ticket = tickets / f"{number:020d}.json"
        record(ticket, dict(ticket=number, **info))
    log("enqueued", ticket=number, root=str(path), **info)
    acquired = False
    try:
        while True:
            with locked(meta):
                head = sorted(tickets.glob("*.json"))[0]
                owner = json.loads(active.read_text()) if active.exists() else None
                head_info = json.loads(head.read_text())
            s = snapshot()
            log("queue_check", head=head_info, active=owner, inventory=s)
            for marker, desc in ((head, head_info), (active, owner)):
                if desc is None:
                    continue
                fields = proc_fields(desc["pid"])
                if fields is None or fields[19] != desc["started_proc"]:
                    with locked(meta):
                        if marker.exists() and json.loads(marker.read_text()) == desc:
                            raise RuntimeError("Stale ticket/owner requires normal recovery approval")
            if head == ticket and owner is None and idle(s):
                try:
                    with locked(path / "device.lock", nonblocking=True):
                        if not idle(snapshot()):
                            continue
                        with locked(meta):
                            assert sorted(tickets.glob("*.json"))[0] == ticket and not active.exists()
                            record(active, dict(ticket=number, **info))
                            ticket.unlink()
                        acquired = True
                        log("lease_acquired", ticket=number, queue_wait_seconds=time.monotonic()-started, **info)
                        safe_to_clear = False
                        try:
                            code = task(args, snapshot)
                            safe_to_clear = True
                            return code
                        finally:
                            if safe_to_clear:
                                with locked(meta):
                                    assert json.loads(active.read_text())["pid"] == os.getpid()
                                    active.unlink()
                                log("lease_released", ticket=number)
                            else:
                                log("lease_needs_operator_review", ticket=number)
                except BlockingIOError:
                    pass
            time.sleep(POLL)
    finally:
        if not acquired:
            with locked(meta):
                ticket.unlink(missing_ok=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f"queue interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    raise SystemExit(main())
SHARED_QUEUE_SOURCE
queue_dir=/home/h60072769/gru/.model_device_queue/v1
queue=$queue_dir/run.py
shared=/workspace/.model_device_queue/v1
expected_sha=a53429177c80945acd518719ef3629489fe8b164b33aaa58bfa3cd465f8b5c5a
check_sha() {
  local expected=$1 file=$2 actual
  actual=$(sha256sum -- "$file") || return 78
  if [[ "${actual%% *}" != "$expected" ]]; then
    printf 'SHA256 不匹配，保留现有文件 %s\n  expected=%s\n  actual=%s\n' "$file" "$expected" "${actual%% *}" >&2
    return 78
  fi
  printf '%s\n' "$actual"
}
if [[ -e "$shared" || -L "$shared" ]]; then
  if [[ -d "$queue_dir" && ! "$queue_dir" -ef "$shared" ]]; then
    home_state=$(find "$queue_dir" -mindepth 1 -maxdepth 1 -print -quit)
    if [[ -n "$home_state" ]]; then
      echo "发现两个独立且非空的队列目录，请由队列维护者确认工单状态" >&2
      exit 78
    fi
  fi
  queue_dir=$shared
  queue=$queue_dir/run.py
  # The byte hash of the shared runner is also pinned by the ALSTM launcher.
  expected_sha=cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3
  if [[ ! -f "$queue" || ! -r "$queue" ]]; then
    printf 'A100 共用目录存在，但无法读取入口 %s；请提供 ls -ld 输出\n' "$queue" >&2
    ls -ld -- "$queue_dir" "$queue" >&2 || true
    exit 78
  fi
elif [[ ! -e "$queue" && ! -L "$queue" ]]; then
  check_sha "$expected_sha" "$work/run.py"
  if ! mkdir -p -- "$queue_dir" || [[ ! -w "$queue_dir" ]]; then
    echo "A100 共用目录 $queue_dir 不可写，请由设备管理员在共用宿主机路径建立目录并分配队列权限" >&2
    exit 78
  fi
  staged=$(mktemp "$queue_dir/.run.py.XXXXXXXX")
  cp -- "$work/run.py" "$staged"
  chmod 0644 "$staged"
  # A simultaneous installer may publish the same file first. Never replace it.
  if ! ln -T -- "$staged" "$queue"; then
    [[ -f "$queue" ]] || exit 78
  fi
  rm -f -- "$staged"
  staged=
fi
check_sha "$expected_sha" "$queue"
python3 "$queue" --kind gpu --index "$gpu" --inspect
if [[ "$mode" == --inspect ]]; then exit 0; fi
cat > "$work/a100_probe.sh" <<'FROZEN_GRU_PROBE'
#!/usr/bin/env bash
set -euo pipefail
queue=${A100_QUEUE:-/workspace/.model_device_queue/v1/run.py}
test -r "$queue" || { echo "缺少已验证的 A100 共用队列入口: $queue" >&2; exit 78; }
gpu=${A100_GPU:-5}; export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
cat > "$tmp" <<'PY'
import ctypes as c, hashlib, json, torch
from torch.profiler import profile, ProfilerActivity
assert torch.__version__=="2.10.0a0+b4e4ee81d3.nv25.12" and torch.version.cuda=="13.1"
assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
torch.set_num_threads(1)
def make(shape,k):
    x=torch.arange(shape.numel(),dtype=torch.int64)
    v=(x*(53+k*12)+(x//67)*(173+k*7)+(x//1031)*193+k*113)%2047-1023
    return (v.float()*2.0**(-10 if k<=3 else -13)).reshape(shape).cuda()
def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
inputs=[make(torch.Size(s),k) for k,s in enumerate([(800,192),(800,192),(800,64),(192,),(192,),(800,64)],1)]
i,g,h,bi,bg,dy=inputs
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
    y,ws=torch.ops.aten._thnn_fused_gru_cell(i,g,h,bi,bg)
    torch.cuda.synchronize()
assert ws.shape==(800,320) and all(v.is_contiguous() and v.dtype==torch.float32 for v in inputs)
r,z,n,prev,t=ws.chunk(5,1)
ir,iz,ix=i.chunk(3,1); gr,gz,gx=g.chunk(3,1)
bir,biz,bix=bi.chunk(3); bgr,bgz,bgx=bg.chunk(3)
a=((ir+gr)+bir)+bgr
e=(-a).exp(); x=ix+bix
fma=c.CDLL("libm.so.6").fmaf; fma.argtypes=[c.c_float]*3; fma.restype=c.c_float
def fused(a,b,d):
    triples=zip(*(v.cpu().flatten().tolist() for v in (a,b,d)))
    return torch.tensor([fma(*v) for v in triples],dtype=torch.float32).reshape(800,64).cuda()
q=fused(r,t,x); product=r*t; split=x+product
f,s=q.tanh(),split.tanh()
za=1/(1+(-(((iz+gz)+biz)+bgz)).exp())
ra=1/(1+e); ya=fused(z,prev-n,n)
ids=[k*51199//31 for k in range(32)]
def bits(*t):
    return torch.stack(t,-1).reshape(-1,len(t)).cpu().contiguous().view(torch.int32)[ids].tolist()
counts={k:int((u.contiguous().view(torch.int32)==v.contiguous().view(torch.int32)).sum()) for k,u,v in
        [('r',ra,r),('z',za,z),('hn_bias',gx+bgx,t),('n_fma',f,n),('n_split',s,n),('y',ya,y)]}
kernels=sorted({e.name for e in prof.events() if str(e.device_type).endswith(".CUDA")})
print("GRU_N_BOUNDARY_BEGIN")
print(json.dumps(dict(inputs=list(map(sha,inputs)),native_hashes=dict(y=sha(y),workspace=sha(ws)),kernels=kernels,counts=counts,coords=ids,
 native_columns="r z n prev hn_bias y", native=bits(r,z,n,prev,t,y),aux_columns="reset_arg exp r in_bias hn_bias mul fma tanh_fma split tanh_split z y",
 aux=bits(a,e,ra,x,gx+bgx,product,q,f,split,s,za,ya),build=torch.__config__.show()),separators=(",",":")))
print("GRU_N_BOUNDARY_END")
PY
python3 "$queue" --kind gpu --index "$gpu" --model GRU --task aligned-gru-n-boundary --task-seconds 90 -- python3 "$tmp"
FROZEN_GRU_PROBE
check_sha b8f86da95dfb512eb9f795e68f97a1d5cf5468526d7d2401be7e9faea0393c1b "$work/a100_probe.sh"
A100_QUEUE="$queue" A100_GPU="$gpu" bash "$work/a100_probe.sh"
A100_QUEUE_BOOTSTRAP
