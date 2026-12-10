bash <<'GRU_CONTROLLED'
set -euo pipefail
echo GRU_CUDNN_CONTROLLED_BEGIN
trap 'printf "GRU_CUDNN_CONTROLLED_END status=%s\n" "$?"' EXIT
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=20261123
work=$(mktemp -d /tmp/gru_cudnn_controlled.XXXXXX)
echo "local=$work"
cat > "$work/probe.py" <<'PY'
import ctypes
import ctypes.util
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

H = 64
MID = [1.0, 1.0 + 2**-11 - 2**-23, 1.0 + 2**-11, 1.0 + 2**-11 + 2**-23, 1.0 + 2**-10]
PERSIST = {
    "void RNN_blockPersist_fp_GRU<float, float, float, 64>(float const*, float*, float const*, float*, float const*, float const*, float*, int, int, int, int, int, int)",
    "void persistRNN_addBias<float, float>(cudnnRNNMode_t, int, int, float*, float*)",
}

def word(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]

def from_word(v):
    return struct.unpack("<f", struct.pack("<I", v))[0]

def f32(v):
    return from_word(word(v))

def conversion(v, mode):
    w = word(v)
    if mode == "fp32":
        return v
    if mode == "tf32_nearest_even":
        w += 4095 + ((w >> 13) & 1)
    return from_word(w & ~8191)

def sigmoid(v):
    return 1 / (1 + math.exp(-v))

def hidden(v):
    return f32(0.5 * math.tanh(v))

def gate(r, z, ni, nh, h=0):
    n = math.tanh(ni + sigmoid(r) * nh)
    return f32((1 - sigmoid(z)) * n + sigmoid(z) * h)

def fused(a, b, c):
    fn = ctypes.CDLL(ctypes.util.find_library("m") or None).fmaf
    fn.argtypes = (ctypes.c_float,) * 3
    fn.restype = ctypes.c_float
    return fn(a, b, c)

def emit(kind, data):
    print("RESULT", kind, json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)

def expected():
    modes = ("fp32", "tf32_nearest_even", "tf32_truncate")
    r, q = f32(sigmoid(1)), f32(0.8)
    ni = -f32(r*q)
    n = f32(math.tanh(-0.78125))
    z = r
    hp = 0.875
    return {
        "midpoint_candidate_oracles": {
            mode: [hidden(conversion(x, mode) - 1) for x in MID] for mode in modes
        },
        "r_gate": gate(0.5, 0, 0.125, 0.5),
        "z_gate": gate(0, -0.5, 0.25, 0, 0.375),
        "candidate_bias_split": [gate(0, 0, i, r) for i, r in [(0.5, 0.25), (0.25, 0.5)]],
        "candidate_bias_unscaled_merge": hidden(0.75),
        "r_bias_order_residual_0_or_half": [gate(r, 0, 0, 0.5) for r in (0, 0.5)],
        "z_bias_order_residual_0_or_half": [gate(0, z, 0.25, 0) for z in (0, 0.5)],
        "cancel_fp32_product_first_vs_exact_dot": [hidden(0), hidden(-2**-26)],
        "sum_lost_vs_preserved": [hidden(0), hidden(2**-13)],
        "candidate_split_vs_fma_given_nominal_r": [0.0, hidden(fused(r, q, ni))],
        "writeback_nominal_old_split_fma": [
            f32(f32(f32(1-z)*n)+f32(z*hp)), f32(n+f32(z*f32(hp-n))), fused(z, f32(hp-n), n)
        ],
    }

def row(rnn, kind, layer, gate_id, channel, values, columns=slice(None)):
    tensor = getattr(rnn, f"{kind}_l{layer}")
    idx = gate_id * H + channel
    if kind.startswith("bias"):
        tensor[idx] = values
    else:
        tensor[idx, columns] = tensor.new_tensor(values)

def setup(torch, name):
    rnn = torch.nn.GRU(20, 64, num_layers=2, batch_first=True, device="cuda").train()
    x = torch.zeros(800, 20, 20, device="cuda")
    h = torch.zeros(2, 800, 64, device="cuda")
    with torch.no_grad():
        for p in rnn.parameters():
            p.zero_()
        if name == "bias":
            for k, a, b in [(0, 1, -0.5), (1, 0, 0)]:
                row(rnn, "bias_ih", 1, 0, k, a)
                row(rnn, "bias_hh", 1, 0, k, b)
            row(rnn, "bias_ih", 1, 1, 1, -1)
            row(rnn, "bias_hh", 1, 1, 1, 0.5)
            h[1, :, 1] = 0.375
            for k, ni, nh in [(0, 0.125, 0.5), (1, 0.25, 0), (2, 0.5, 0.25), (3, 0.25, 0.5)]:
                row(rnn, "bias_ih", 1, 2, k, ni)
                row(rnn, "bias_hh", 1, 2, k, nh)
            # Same gate value witnesses constrain the candidate and writeback tests.
            r, q = f32(sigmoid(1)), f32(0.8)
            for k, ni, nh in [(4, -f32(r*q), q), (5, 0, 1)]:
                row(rnn, "bias_ih", 1, 0, k, 1)
                row(rnn, "bias_ih", 1, 2, k, ni)
                row(rnn, "bias_hh", 1, 2, k, nh)
            for k in (6, 7):
                row(rnn, "bias_ih", 1, 1, k, 1)
                h[1, :, k] = 0.875
            for k in (6, 8):
                row(rnn, "bias_ih", 1, 2, k, -0.78125)
        elif name == "bias_order":
            h[1, :, 31] = 0.5
            for g, k in [(0, 0), (1, 1)]:
                row(rnn, "bias_ih", 1, g, k, 2**24)
                row(rnn, "bias_hh", 1, g, k, -(2**24))
                row(rnn, "weight_hh", 1, g, k, 1, 31)
            row(rnn, "bias_hh", 1, 2, 0, 0.5)
            row(rnn, "bias_ih", 1, 2, 1, 0.25)
        elif name == "input_and_link":
            x[:5, 19, 0] = x.new_tensor(MID)
            x[:, 19, 1] = 1
            x[:, 19, 2:4] = 1
            x[:, 19, 4:6] = x.new_tensor([1-2**-13, 1])
            x[:, 19, 6:9] = x.new_tensor([1, 2**-13, 1])
            for k in range(5):
                row(rnn, "weight_ih", 0, 2, k, [MID[k], -1], slice(2, 4))
            for k, c, coeff in [(5, slice(0, 2), [1,-1]), (6, slice(4, 6), [1+2**-13,-1]),
                                (7, slice(6, 9), [4096,1,-4096])]:
                row(rnn, "weight_ih", 0, 2, k, coeff, c)
            # Positive carrier and inactive prefix give a direct L0 terminal witness.
            for k in range(5):
                x[k, 19, 9] = math.atanh(0.5 * MID[k])
            x[:, 19, 10] = math.atanh(0.5)
            for k, c in [(8,9),(9,10)]:
                row(rnn, "weight_ih", 0, 2, k, 1, c)
            row(rnn, "weight_ih", 1, 2, 0, [1,-1], slice(8, 10))
            for k in range(5):
                row(rnn, "weight_ih", 1, 2, k+1, [MID[k],-1], slice(8, 10))
        elif name == "recurrent":
            for l in range(2):
                h[l, :5, 20] = h.new_tensor(MID)
                h[l, :, 21:24] = 1
                row(rnn, "weight_hh", l, 2, 0, [2,-2], slice(20, 22))
                for k in range(5):
                    row(rnn, "weight_hh", l, 2, k+1, [2*MID[k],-2], slice(22, 24))
            # L0 step 0 only reaches the external output through this calibrated L1 map.
            for k in range(6):
                row(rnn, "weight_ih", 1, 2, k+8, 2, k)
        else:
            raise ValueError(name)
        rnn.flatten_parameters()
    return rnn, x.requires_grad_(), h.requires_grad_()

def main(work):
    import torch
    from torch.profiler import profile, ProfilerActivity
    emit("launch_mode", "direct_gpu5")
    assert torch.__version__ == "2.10.0a0+b4e4ee81d3.nv25.12" and torch.version.cuda == "13.1"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
    assert torch.backends.cudnn.version() == 91700
    flags = [torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32]
    assert all(flags), flags
    assert not torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert torch.get_float32_matmul_precision() == "high"
    emit("identity", dict(shape=[800,20,20], layers=2, hidden=64, flags=flags,
                         torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                         deterministic=torch.backends.cudnn.deterministic, benchmark=torch.backends.cudnn.benchmark))
    emit("expected", expected())
    for name in ("bias", "bias_order", "input_and_link", "recurrent"):
        rnn, x, h = setup(torch, name)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            y, last = rnn(x, h)
            torch.cuda.synchronize()
        events = prof.events()
        kernels = sorted({e.name for e in events if str(e.device_type).endswith(".CUDA")})
        prof.export_chrome_trace(str(work / f"{name}.trace.json"))
        def pack(t):
            a = t.detach().cpu().contiguous()
            assert bool(torch.isfinite(a).all())
            return {"values": a.tolist(), "fp32_hex": [f"{word(i):08x}" for i in a.flatten().tolist()]}
        if name == "input_and_link":
            coords = {"l0_final": pack(last[0,:5,:10]), "top_previous": pack(y[:5,18,:2]), "top_final": pack(y[:5,19,:6])}
            coords["top_prefix_zero"] = not bool(torch.count_nonzero(y[:, :19]))
            native_l0 = coords["l0_final"]["values"]
            coords["top_final_reference_using_observed_l0"] = {
                mode: [
                    [hidden(conversion(a[8], mode)-conversion(a[9], mode)),
                     *[hidden(conversion(w, mode)*conversion(a[8], mode)-conversion(a[9], mode)) for w in MID]]
                    for a in native_l0
                ]
                for mode in ("fp32", "tf32_nearest_even", "tf32_truncate")
            }
        elif name == "recurrent":
            coords = {"l1_step0_direct": pack(y[:5,0,:6]), "l0_step0_via_l1": pack(y[:5,0,8:14])}
        else:
            coords = {"l1_step0_direct": pack(y[0,0,:(9 if name=="bias" else 2)])}
        emit("case", dict(name=name, native_op=any(e.name=="aten::_cudnn_rnn" for e in events),
                          archive_forward_anchors=PERSIST<=set(kernels),
                          kernels=[k for k in kernels if any(v in k.lower() for v in ("persist","sgemm","tensorop"))],
                          packing=[p.storage_offset() for p in rnn._flat_weights],
                          storage_groups=len({p.untyped_storage().data_ptr() for p in rnn._flat_weights}),
                          operands_sha256=[hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                                           for p in [x,h,*rnn.parameters()]],
                          coords=coords))
    emit("complete", {"groups": 4, "updates": 0, "train_steps": 0})

if __name__ == "__main__":
    main(Path(sys.argv[1]))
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
timeout --signal=TERM --kill-after=5s 180s python3 -u "$work/probe.py" "$work" 2>&1 | tee "$work/receipt.log"
GRU_CONTROLLED
