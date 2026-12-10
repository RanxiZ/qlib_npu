"""Original cuDNN path and isolated numeric witnesses, zero optimizer updates."""
import copy
import json
import re
import subprocess
from pathlib import Path

from probe import (CONFIG, SEQ, WORK, ProfilerActivity, YAML, fingerprint,
                   init_instance_by_config, mod, profile, qlib, raw, report, sha,
                   state, torch)

BASE_H = "bbfb6695cb666d0f0582c8f92d025642fda4b1c5af7e809c38d4d8e4993cce1f"

def capture(name, gru, x, h0, expected=None):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as pr:
        y, hn = gru(x, h0)
        torch.cuda.synchronize()
    pr.export_chrome_trace(str(WORK / (name + ".json")))
    events = [e for e in pr.events() if e.name == "aten::_cudnn_rnn"]
    event, = events
    kernels = [k.name for k in event.kernels]
    if not kernels:
        raise RuntimeError("No CUDA kernel association for " + name)
    sig = (event.input_shapes, kernels)
    report("dispatch", dict(case=name, same_as_reference=None if expected is None else sig == expected,
                            operand_shapes=event.input_shapes, kernels=kernels))
    assert torch.isfinite(y).all() and torch.isfinite(hn).all()
    return y.detach(), sig

def pair(name, gru, x0, x1, h0, reference, channels):
    y0, k0 = capture(name + "_control", gru, x0, h0, reference)
    y1, k1 = capture(name + "_perturbed", gru, x1, h0, reference)
    report("pair", dict(case=name, both_same_dispatch=k0 == k1 == reference,
                       samples=[raw(t[0, :2, channels]).tolist() for t in (y0, y1)],
                       sha=[fingerprint(t) for t in (y0, y1)]))
    return y0, y1

def splits(gru, x, h0, baseline):
    copies = []
    for i in range(2):
        one = torch.nn.GRU(64, 64, batch_first=True).to(x.device, x.dtype).train()
        one.load_state_dict({k: getattr(gru, k.replace("_l0", f"_l{i}")) for k in one.state_dict()})
        one.flatten_parameters()
        copies.append(one)
    h, s0 = capture("split_l0", copies[0], x, h0[:1])
    y, _ = capture("split_l1", copies[1], h, h0[1:])
    delta = raw(y).double() - raw(baseline).double()
    exact = fingerprint(y) == BASE_H
    report("split", dict(exact=exact, layer0_sha=fingerprint(h), top_sha=fingerprint(y),
                         rms=float(delta.square().mean().sqrt()), max=float(delta.abs().max())))
    return copies[0], s0, exact

def witnesses(gru, x, h0, ref, scope):
    frozen = json.loads((WORK / "expected.json").read_text())
    altered = copy.deepcopy(gru)
    altered.flatten_parameters()
    zeros = torch.zeros_like(x)
    lo = 2.0 ** -12
    # Independent output channels encode three operand witnesses in the same dispatch.
    with torch.no_grad():
        for p in altered.parameters():
            p.zero_()
        if gru.num_layers == 2:
            # A separate, calibrated n-only relay keeps the production layer count.
            for channel in range(6):
                altered.weight_ih_l1[128 + channel, channel] = 1
        # Channel 0 tests X rounding; channel 1 tests W rounding; 2 tests dot accumulation.
        altered.weight_ih_l0[128, 0] = 2.0 ** -3
        altered.weight_ih_l0[129, 1] = 1 + lo
        altered.weight_ih_l0[130, 2:5] = x.new_tensor([1, 2.0 ** -24, -1])
        altered.weight_ih_l0[131, 5] = 2.0 ** -24
        altered.bias_ih_l0[131] = 1.0
        altered.bias_hh_l0[131] = -2.0
        altered.bias_ih_l0[132] = 0.25
        altered.bias_hh_l0[133] = 0.5
    control, test = zeros.clone(), zeros.clone()
    control[0, 0, :2] = x.new_tensor([1, 2.0 ** -3])
    test[0, 0, :6] = x.new_tensor([1 + lo, 2.0 ** -3, 1, 1, 1, 1])
    y0, y1 = pair(scope + "_witness", altered, control, test, h0, ref, [0, 1, 2, 3, 4, 5])
    # W-only comparison reuses the exact same input and changes only the witness weight.
    with torch.no_grad():
        altered.weight_ih_l0[129, 1] = 1
    rounded, signature = capture(scope + "_round_w", altered, test, h0, ref)
    report("witness", dict(expected=frozen, actual=[float(y1[0, 0, 0]), float(y1[0, 0, 1]),
            float(y1[0, 0, 2]), float(y1[0, 0, 3])], x_control=float(y0[0, 0, 0]),
            w_control=float(rounded[0, 0, 1]), w_control_same_dispatch=signature == ref,
            provenance=scope))

def provenance():
    maps = Path("/proc/self/maps").read_text().splitlines()
    libs = sorted({line.split()[-1] for line in maps if "/libcudnn" in line and line.split()[-1].startswith("/")})
    builds = {}
    for lib in libs:
        try:
            info = subprocess.check_output(["readelf", "-n", lib], text=True, timeout=2, stderr=subprocess.DEVNULL)
            match = re.search(r"Build ID:\s*(\w+)", info)
            builds[Path(lib).name] = match[1] if match else "UNKNOWN"
        except (OSError, subprocess.SubprocessError):
            builds[Path(lib).name] = "UNKNOWN"
    api_path = WORK / "cudnn_api.log"
    fields = re.compile(r"^\s*(algo(?:rithm)?|mathType|mathPrec(?:ision)?|dataType|biasMode|numLayers|inputMode|weightSpaceSize)\s*:", re.I)
    observed = []
    current = None
    if api_path.is_file():
        for line in api_path.read_text(errors="replace").splitlines():
            if "function cudnn" in line:
                current = re.search(r"function (cudnn\w+)", line)
            elif fields.match(line) and current and "RNN" in current[1]:
                fact = (current[1], line.strip())
                if fact not in observed:
                    observed.append(fact)
    report("descriptor", observed if observed else "UNKNOWN")
    report("build", dict(torch=torch.__version__, cudnn=torch.backends.cudnn.version(), libraries=builds))

def main():
    assert sha(CONFIG.read_bytes()) == "e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4"
    assert sha(Path(mod.__file__).read_bytes()) == "74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362"
    assert torch.__version__ == "2.10.0a0+b4e4ee81d3.nv25.12" and torch.backends.cudnn.version() == 91700
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = YAML(typ="safe", pure=True).load(CONFIG.read_text())
    qlib.init(**cfg["qlib_init"])
    model = init_instance_by_config(cfg["task"]["model"])
    dataset = init_instance_by_config(cfg["task"]["dataset"])

    class Complete(Exception):
        pass

    def first(loader):
        assert model.seed == 20261123 and not model.train_optimizer.state
        net = model.ALSTM_model.train()
        identity = state(net)
        assert identity == "2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3"
        data, weight = next(iter(loader))
        assert [fingerprint(v) for v in (data, weight)] == [
            "4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400",
            "e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c"]
        x = net.net(data[:, :, :-1].to(model.device).float())
        h0 = x.new_zeros(2, 800, 64)
        assert x.shape == SEQ and fingerprint(x) == "393acc0061203d83267541bcebd40700c0c97dedf03052553e5532b40126aa1a"
        assert fingerprint(h0) == "d58201a30b35a60612306667b083ca4dfaf9efa107386fff36188e42c34c3c19"
        baseline, reference = capture("baseline", net.rnn, x, h0)
        assert fingerprint(baseline) == BASE_H
        report("baseline", dict(sha=BASE_H, state=identity, h0_nonzero=0))
        provenance()
        # Same two-layer descriptor with an isolated L1 bias/readout. L0 must be unobservable here.
        decoupled = copy.deepcopy(net.rnn)
        decoupled.flatten_parameters()
        with torch.no_grad():
            decoupled.weight_ih_l1.zero_()
            decoupled.bias_ih_l1[128] = 0.25
            decoupled.bias_hh_l1[129] = 0.5
        p, q = pair("dual_l1_decouple", decoupled, x, torch.zeros_like(x), h0, reference, [0, 1])
        report("decouple", dict(exact=fingerprint(p) == fingerprint(q)))
        witnesses(net.rnn, x, h0, reference, "dual_relay")
        split, split_ref, exact = splits(net.rnn, x, h0, baseline)
        if exact:
            witnesses(split, x, h0[:1], split_ref, "split_l0_auxiliary")
        else:
            report("skip", "Split witness skipped because the top sequence did not reproduce")
        assert state(net) == identity and not model.train_optimizer.state
        assert all(p.grad is None for p in net.parameters())
        report("complete", dict(updates=0, native_layer0_internal="UNKNOWN",
                               production_attribution="requires actual matching descriptors and numeric witness"))
        raise Complete

    model.train_epoch = first
    try:
        model.fit(dataset)
    except Complete:
        return
    raise RuntimeError("Frozen loader did not enter the first training batch")

if __name__ == "__main__":
    main()
