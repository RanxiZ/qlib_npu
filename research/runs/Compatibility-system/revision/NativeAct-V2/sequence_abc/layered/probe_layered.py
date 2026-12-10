"""Fixed real VJP and frozen n-channel witnesses for native cuDNN."""
import copy
import json
from pathlib import Path
import struct
from fractions import Fraction

from probe import (CONFIG, WORK, ProfilerActivity, YAML, fingerprint,
                   init_instance_by_config, mod, profile, qlib, raw, report, sha, state, torch)
from probe_step0 import capture, provenance

A0_H = "bbfb6695cb666d0f0582c8f92d025642fda4b1c5af7e809c38d4d8e4993cce1f"
A0_X = "393acc0061203d83267541bcebd40700c0c97dedf03052553e5532b40126aa1a"
A0_U = "949f58a93fc17da3cb8d04ae029403cbba53b1b3ab7375330728008bc4966c11"
A0_H0 = "1c89d40c9aaecd27c29d100f50117a2cf8c4307c17b5c309e9f2a6a6fd6698dc"

def one_layer(gru, index, x):
    layer = torch.nn.GRU(64, 64, batch_first=True, device=x.device, dtype=x.dtype).train()
    layer.load_state_dict({key: getattr(gru, key.replace("_l0", f"_l{index}")) for key in layer.state_dict()})
    layer.flatten_parameters()
    return layer

def dispatch(prof, label, expected_forwards):
    events = [e for e in prof.events() if e.name in {"aten::_cudnn_rnn", "aten::_cudnn_rnn_backward"}]
    assert sum(e.name == "aten::_cudnn_rnn" for e in events) == expected_forwards
    assert sum(e.name == "aten::_cudnn_rnn_backward" for e in events) == expected_forwards
    report("vjp_dispatch", [label, [[e.name, e.input_shapes, [k.name for k in e.kernels]] for e in events]])
    return [(e.input_shapes, [k.name for k in e.kernels]) for e in events if e.name == "aten::_cudnn_rnn"]

def run_vjp(gru, layers, xx, init, upstream, external_params):
    x = xx.detach().requires_grad_(True)
    h0 = init.detach().requires_grad_(True)
    if layers is None:
        named = dict(gru.named_parameters())
        label, count = "dual", 1
    else:
        named = {key: getattr(layers[int(key[-1])], key[:-1] + "0") for key, _ in gru.named_parameters()}
        label, count = "split", 2
    for key, p in named.items():
        assert fingerprint(getattr(gru, key)) == fingerprint(p)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        if layers is None:
            out, hn = gru(x, h0)
            mid = None
        else:
            mid, hn0 = layers[0](x, h0[:1])
            out, hn1 = layers[1](mid, h0[1:])
            hn = torch.cat((hn0, hn1), 0)
        dx, dh0, *params = torch.autograd.grad(out, (x, h0, *named.values()), upstream)
        ext_w, ext_b = torch.autograd.grad(xx, external_params, dx, retain_graph=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(WORK / f"{label}_vjp_trace.json"))
    signatures = dispatch(prof, label, count)
    values = dict(H=out, h_n=hn, dX=dx, dh0=dh0, d_external_weight=ext_w, d_external_bias=ext_b)
    values.update({"d_" + key: param for key, param in zip(named, params)})
    values = {key: raw(val) for key, val in values.items()}
    assert all(torch.isfinite(value).all() for value in values.values())
    torch.save(values, WORK / f"{label}_vjp_local.pt")
    report("vjp_fingerprints", [label, {k: fingerprint(v) for k, v in values.items()}])
    if mid is not None:
        report("split_boundary", dict(layer0=fingerprint(mid), l1_input=fingerprint(mid), shape=list(mid.shape),
                                      stride=mid.stride(), matches_archived_l0=fingerprint(mid) == A0_H0))
    return values, signatures

def unbits(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]

def cleared(layer):
    replica = copy.deepcopy(layer)
    replica.flatten_parameters()
    with torch.no_grad():
        for p in replica.parameters():
            p.zero_()
    return replica

def witness_panel(index, layer, x, h0, reference, frozen):
    samples = cleared(layer)
    anchors = cleared(layer)
    stimuli = torch.zeros_like(x)
    zero = torch.zeros_like(x)
    logits = {}
    with torch.no_grad():
        for row in frozen["rows"]:
            channel = row["row"]
            positions = row["k"] if isinstance(row["k"], list) else [row["k"]]
            xs = row["x_bits"] if isinstance(row["x_bits"], list) else [row["x_bits"]]
            ws = row["w_bits"] if isinstance(row["w_bits"], list) else [row["w_bits"]]
            for k, xx, ww in zip(positions, xs, ws, strict=True):
                stimuli[channel, 0, k] = unbits(xx)
                samples.weight_ih_l0[128 + channel, k] = unbits(ww)
            if "bias_ih_bits" in row:
                samples.bias_ih_l0[128 + channel] = unbits(row["bias_ih_bits"])
            for value in row["logits"].values():
                if value not in logits:
                    logits[value] = len(logits)
                    assert logits[value] < 64
                    anchors.bias_ih_l0[128 + logits[value]] = float(Fraction(value))
    actual, case_sig = capture(f"l{index}_stimulus", samples, stimuli, h0, reference)
    values, anchor_sig = capture(f"l{index}_anchors", anchors, zero, h0, reference)
    same_dispatch = case_sig == anchor_sig == reference
    rows = []
    for row in frozen["rows"]:
        n = row["row"]
        y = float(actual[n, 0, n])
        expected = {key: float(values[0, 0, logits[affine]]) for key, affine in row["logits"].items()}
        rows.append(dict(row=n, kind=row["kind"], actual=y, native_anchors=expected,
                         signed_differences={key: y - val for key, val in expected.items()}))
    report("panel", dict(layer=index, matrix_bits_sha256=frozen["matrix_bits_sha256"],
                        same_dispatch=same_dispatch, rows=rows,
                        stimulus_sha=fingerprint(actual), anchors_sha=fingerprint(values)))

def compare_offline(dual, split):
    import numpy as np
    result = {}
    for key, a in dual.items():
        b = split[key]
        delta = b.numpy().astype("float64") - a.numpy().astype("float64")
        absolute = np.abs(delta)
        result[key] = dict(a100_dual_first=float(a.flatten()[0]), a100_split_first=float(b.flatten()[0]),
                           mean_signed=float(delta.mean()), mae=float(absolute.mean()),
                           rms=float(np.sqrt(np.mean(delta * delta))),
                           p99=float(np.partition(absolute.ravel(), (99 * absolute.size + 99) // 100 - 1)[(99 * absolute.size + 99) // 100 - 1]), maximum=float(absolute.max()))
    report("vjp_error", result)

def main():
    assert sha(CONFIG.read_bytes()) == "e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4"
    assert sha(Path(mod.__file__).read_bytes()) == "74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362"
    assert torch.__version__ == "2.10.0a0+b4e4ee81d3.nv25.12" and torch.backends.cudnn.version() == 91700
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = YAML(typ="safe", pure=True).load(CONFIG.read_text())
    qlib.init(**cfg["qlib_init"])
    model, dataset = (init_instance_by_config(cfg["task"][key]) for key in ("model", "dataset"))
    frozen = json.loads((WORK / "expected.json").read_text())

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
        incoming = data[:, :, :-1].to(model.device).float()
        y, weight = data[:, -1, -1].to(model.device), weight.to(model.device)
        taps = {}
        projection = net.net.fc_in
        hooks = [
            projection.register_forward_hook(lambda _, a, out: taps.update(P=out)),
            net.rnn.register_forward_hook(lambda _, a, out: taps.update(X=a[0], H=out[0])),
        ]
        try:
            predictions = net(incoming)
        finally:
            for hook in hooks:
                hook.remove()
        loss = model.loss_fn(predictions, y, weight)
        upstream, = torch.autograd.grad(loss, taps["H"], retain_graph=True)
        x = taps["X"]
        assert tuple(x.shape) == (800, 20, 64) and fingerprint(x) == A0_X
        assert fingerprint(taps["H"]) == A0_H and fingerprint(upstream) == A0_U
        h0 = x.new_zeros(2, 800, 64)
        indices = torch.linspace(0, x.numel() - 1, 32, dtype=torch.int64)
        report("upstream", dict(operands=[fingerprint(t) for t in (incoming, projection.weight, projection.bias)],
                                P_sha=fingerprint(taps["P"]), X_sha=fingerprint(x), U_sha=fingerprint(upstream),
                                loss=float(loss.detach()), samples={k: raw(taps[k]).flatten()[indices].tolist() for k in ("P", "X")}))
        params = projection.weight, projection.bias
        dual, _ = run_vjp(net.rnn, None, x, h0, upstream.detach(), params)
        assert fingerprint(dual["H"]) == A0_H
        layers = [one_layer(net.rnn, layer, x) for layer in (0, 1)]
        split, split_signatures = run_vjp(net.rnn, layers, x, h0, upstream.detach(), params)
        # Compare full outputs and public gradients even when some tensors differ.
        compare_offline(dual, split)
        provenance()
        for index, layer in enumerate(layers):
            witness_panel(index, layer, x, h0[:1], split_signatures[index], frozen)
        assert state(net) == identity and not model.train_optimizer.state
        assert all(param.grad is None for param in net.parameters())
        report("complete", dict(updates=0, cross_device_strict_real_input="UNKNOWN: archived X differs"))
        raise Complete

    model.train_epoch = first
    try:
        model.fit(dataset)
    except Complete:
        return
    raise RuntimeError("Frozen loader did not enter real first-batch scope")

if __name__ == "__main__":
    main()
