bash <<'GRU_SEQUENCE_RUN'
set -euo pipefail
echo GRU_CUDNN_SEQUENCE_BEGIN
trap 'printf "GRU_CUDNN_SEQUENCE_END status=%s\n" "$?"' EXIT
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=20261123
work=$(mktemp -d /tmp/gru_cudnn_sequence_direct.XXXXXX)
echo "local=$work"
cd /home/h60072769/qlib/examples
cat > "$work/probe.py" <<'PY'
import hashlib, inspect, json, sys, time
from pathlib import Path

import qlib, torch
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
from torch.nn import functional as F
from torch.profiler import profile, ProfilerActivity, record_function

def sha(data):
    return hashlib.sha256(data).hexdigest()

def raw(t):
    return t.detach().cpu().contiguous()

def fingerprint(t):
    return sha(raw(t).numpy().astype("<f4", copy=False).tobytes())

def report(tag, value):
    print("RESULT", tag, json.dumps(value, separators=(",", ":"), allow_nan=False), flush=True)

def seeds():
    # Integer arithmetic and a power-of-two scale, independent of CUDA RNG.
    j = torch.arange(800 * 20 * 64, dtype=torch.int64)
    return (((j * 1543 + j // 47 * 617 + 31) % 2047 - 1023)
            .float().mul_(2.0 ** -15).reshape(800, 20, 64))

def decompose(rnn, x, initial, fused):
    u, lasts, layers, tapes = x, [], {}, {}
    for layer, h in enumerate(initial.unbind(0)):
        wi, wh, bi, bh = (getattr(rnn, f"{key}_l{layer}") for key in
                          ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
        with record_function(f"gru_l{layer}_input"):
            projected = F.linear(u, wi, None if fused else bi)
        history, recurrent = [], []
        for v in projected.unbind(1):
            with record_function(f"gru_l{layer}_recurrent"):
                g = F.linear(h, wh, None if fused else bh)
            recurrent.append(g)
            if fused:
                h, _ = torch.ops.aten._thnn_fused_gru_cell(v, g, h, bi, bh)
            else:
                a, b, c = v.chunk(3, 1)
                d, e, f = g.chunk(3, 1)
                r, z = (a + d).sigmoid(), (b + e).sigmoid()
                h = (1 - z) * (c + r * f).tanh() + z * h
            history.append(h)
        u = torch.stack(history, 1)
        layers[f"layer{layer}"] = u
        tapes[f"l{layer}_input"] = (projected,)
        tapes[f"l{layer}_recurrent"] = tuple(recurrent)
        lasts.append(h)
    return u, torch.stack(lasts), layers, tapes

def metrics(a, b):
    delta = b.double() - a.double()
    return [int((a.view(torch.int32) != b.view(torch.int32)).sum()),
            float(delta.square().mean().sqrt()), float(delta.abs().max())]

def first_steps(a, b):
    per_timestep = (a.view(torch.int32) != b.view(torch.int32)).transpose(0, 1).reshape(20, -1)
    return per_timestep.sum(1).tolist()

def compare(base, other):
    for name, a in base.items():
        if name not in other:
            continue
        b = other[name]
        assert a.shape == b.shape
        ids = [0, a.numel() // 3, 2 * a.numel() // 3, a.numel() - 1]
        va, vb = a.flatten()[ids], b.flatten()[ids]
        result = dict(stats=metrics(a, b), indices=ids,
                      bits=[va.view(torch.int32).tolist(), vb.view(torch.int32).tolist()],
                      signed_delta=(vb.double() - va.double()).tolist())
        if name in ("sequence", "layer0"):
            counts = first_steps(a, b)
            result["per_step_unequal"] = counts
            result["first_step_0based"] = next((i for i, n in enumerate(counts) if n), None)
        report("diff", [name, result])

def run(rnn, source, initial, upstream, arm, work):
    x = source.detach().requires_grad_(True)
    h0 = initial.detach().requires_grad_(True)
    assert x.stride() == source.stride()
    rnn.zero_grad(set_to_none=True)
    params = dict(rnn.named_parameters())
    start = time.monotonic()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function(f"gru_{arm}_forward"):
            if arm == "A":
                out, hn = rnn(x, h0)
                assert "CudnnRnnBackward" in str(out.grad_fn) or any(
                    "CudnnRnnBackward" in str(fn) for fn, _ in out.grad_fn.next_functions)
                layers, tapes = {}, {}
            else:
                out, hn, layers, tapes = decompose(rnn, x, h0, fused=arm == "C")
        with record_function(f"gru_{arm}_backward"):
            extra = [t for group in tapes.values() for t in group]
            grads = torch.autograd.grad(out, [x, h0, *params.values(), *extra], upstream)
        torch.cuda.synchronize()
    seconds = time.monotonic() - start
    events = prof.events()
    cpu_ops = sorted({e.name for e in events if "gru" in e.name.lower() or "cudnn_rnn" in e.name.lower()})
    assert arm != "C" or any(e.name == "aten::_thnn_fused_gru_cell" for e in events)
    assert arm != "C" or any("fused_gru_cell_backward" in e.name for e in events)
    prof.export_chrome_trace(str(work / f"{arm}_trace.json"))
    kernels = sorted({e.name for e in events if str(e.device_type).endswith(".CUDA")})
    assert kernels, f"{arm}: CUDA profiler did not capture device kernels"
    # Complete kernel names and their event association stay in the local trace.
    report("dispatch", [arm, dict(ops=cpu_ops, kernels=kernels, profiled_seconds=seconds)])
    observed = {"sequence": out, "final": hn, "dX": grads[0], "dH0": grads[1],
                **{f"d.{key}": grad for key, grad in zip(params, grads[2:])}}
    if "layer0" in layers:
        observed["layer0"] = layers["layer0"]
    offset = 2 + len(params)
    for key, group in tapes.items():
        g = grads[offset:offset + len(group)]
        offset += len(group)
        per_step = raw(g[0] if len(group) == 1 else torch.stack(g, 1))
        assert per_step.shape == (800, 20, 192)
        report("decomposition_only", [arm, key, fingerprint(per_step),
                                     [fingerprint(per_step[:, i]) for i in (0, 9, 19)]])
    assert offset == len(grads)
    assert out.shape == (800, 20, 64) and hn.shape == (2, 800, 64)
    assert torch.equal(out[:, -1], hn[-1])
    for name, v in observed.items():
        assert v.dtype == torch.float32
        v_cpu = raw(v)
        assert bool(torch.isfinite(v_cpu).all())
        report("tensor", [arm, name, list(v.shape), list(v.stride()), fingerprint(v_cpu)])
        observed[name] = v_cpu
    return observed

def main():
    report("launch_mode", "direct_gpu5")
    assert torch.__version__ == "2.10.0a0+b4e4ee81d3.nv25.12" and torch.version.cuda == "13.1"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
    assert torch.backends.cudnn.version() == 91700
    flags = (torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    assert all(flags), flags
    report("environment", [torch.__version__, torch.version.cuda, torch.backends.cudnn.version(),
                           torch.cuda.get_device_name(), flags, torch.backends.cudnn.deterministic,
                           torch.backends.cudnn.benchmark, torch.get_float32_matmul_precision()])
    root = Path("/tmp/gru_a100_five_135o7yej")
    cfg = root / "seeded.yaml"
    a0 = "b4d9ae54eb4143b99a5f6449f3f05260"
    assert len(list((root / "run_1").glob(f"mlruns/*/{a0}/artifacts/params.pkl"))) == 1
    assert sha(cfg.read_bytes()) == "f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375"
    c = YAML(typ="safe").load(cfg)
    assert c["task"]["model"]["kwargs"]["seed"] == 20261123
    qlib.init(**c["qlib_init"])
    model, ds = (init_instance_by_config(c["task"][key]) for key in ("model", "dataset"))
    assert sha(Path(inspect.getfile(type(model))).read_bytes()) == "d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c"
    net = model.GRU_model
    state = hashlib.sha256()
    for key, p in net.state_dict().items():
        state.update(key.encode() + bytes(1) + raw(p).numpy().tobytes())
    assert state.hexdigest() == "b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a"
    assert model.batch_size == 800 and type(model.train_optimizer) is torch.optim.Adam and not model.train_optimizer.state

    class DiagnosticComplete(Exception):
        pass

    def first(loader):
        net.train()
        data, weight = next(iter(loader))
        assert model.device.type == "cuda" and (model.device.index in (None, 0))
        x = data[:, :, :-1].to(model.device).float()
        y = data[:, -1, -1]
        expected = ("598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5",
                    "1e1f5344a982b6e649461bebed11967b53be8f6017c3855c2da6ad82c0da90c1",
                    "e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c")
        batch = (fingerprint(x), sha(raw(y).numpy().tobytes()), sha(raw(weight).numpy().tobytes()))
        assert batch == expected, batch
        rnn = net.rnn
        assert (rnn.num_layers, rnn.input_size, rnn.hidden_size) == (2, 20, 64)
        assert rnn.batch_first and not rnn.bidirectional and rnn.bias and not rnn.dropout
        h0, upstream = x.new_zeros(2, 800, 64), seeds().cuda()
        assert fingerprint(upstream) == "6d578f2f715e2093350f0813132b6b433ce44b186dcaadd72056b26675b7dcb6"
        report("identity", dict(recorder=a0, seed=20261123, init=state.hexdigest(), batch=batch,
                               layouts=[list(t.stride()) for t in (x, h0, upstream)],
                               h0=fingerprint(h0), dY=fingerprint(upstream), training=True))
        work = Path(sys.argv[1])
        for arm in "ABC":
            result = run(rnn, x, h0, upstream, arm, work)
            tmp = work / f"{arm}.pt.tmp"
            torch.save(result, tmp)
            tmp.replace(work / f"{arm}.pt")
            report("arm_saved", arm)
        assert tuple(map(fingerprint, (x, h0, upstream))) == (
            batch[0], "d58201a30b35a60612306667b083ca4dfaf9efa107386fff36188e42c34c3c19",
            "6d578f2f715e2093350f0813132b6b433ce44b186dcaadd72056b26675b7dcb6")
        after = hashlib.sha256()
        for key, p in net.state_dict().items():
            after.update(key.encode() + bytes(1) + raw(p).numpy().tobytes())
        assert after.hexdigest() == state.hexdigest() and not model.train_optimizer.state
        raise DiagnosticComplete

    model.train_epoch = first
    try:
        model.fit(ds, save_path=str(Path(sys.argv[1]) / "unused.pt"))
    except DiagnosticComplete:
        report("complete", dict(arms="ABC", updates=0, native_layer0="UNKNOWN",
                               native_internal_time_reduction="UNKNOWN", stats="bit_diff,rms,max_abs"))
        return
    raise AssertionError("The frozen loader did not enter the diagnostic")

def offline():
    work = Path(sys.argv[1])
    rc = int(sys.argv[3])
    torch.set_num_threads(1)
    arms = {a: torch.load(work / f"{a}.pt", map_location="cpu", weights_only=True)
            for a in "ABC" if (work / f"{a}.pt").is_file()}
    report("offline", dict(device_status=rc, arms=list(arms), scope="direct_complete" if rc == 0 else "direct_partial"))
    for base, other in ("AB", "AC", "BC"):
        if base in arms and other in arms:
            report("pair", base + other)
            compare(arms[base], arms[other])
    if rc == 0:
        assert len(arms) == 3
        report("paired_complete", True)

if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--offline":
        offline()
    else:
        main()
PY
command -v timeout >/dev/null
python3 - "$uuid" <<'GPU_CHECK'
import json, subprocess, sys, xml.etree.ElementTree as ET
uuid = sys.argv[1]
xml = subprocess.check_output(["nvidia-smi", "-q", "-x", "-i", uuid], timeout=15)
gpu, = ET.fromstring(xml).findall("gpu")
records = gpu.find("processes")
if records is None:
    raise SystemExit("GPU process inventory unavailable")
pids = [p.findtext("pid") for p in records.findall("process_info")]
util = int(gpu.findtext("utilization/gpu_util").split()[0])
print("RESULT direct_precheck", json.dumps(dict(uuid=gpu.findtext("uuid"), pids=pids, util=util)))
if gpu.findtext("uuid") != uuid or pids or util:
    raise SystemExit("GPU 5 busy or identity mismatch; probe not started")
GPU_CHECK
rc=0
timeout --signal=TERM --kill-after=5s 180s python3 -u "$work/probe.py" "$work" 2>&1 | tee "$work/receipt.log" || rc=$?
printf 'RESULT direct_device_exit %s\n' "$rc"
offline_rc=0
CUDA_VISIBLE_DEVICES="" python3 -u "$work/probe.py" "$work" --offline "$rc" | tee "$work/offline.log" || offline_rc=$?
if ((rc)); then exit "$rc"; fi
exit "$offline_rc"
GRU_SEQUENCE_RUN
