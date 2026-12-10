"""A0 real-first-batch GPU 2 sequence diagnostic. No optimizer step."""
import hashlib
import json
import sys
from pathlib import Path

import qlib
import torch
from qlib.contrib.model import pytorch_alstm_ts as mod
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function

WORK = Path(sys.argv[1])
CONFIG = Path("/home/h60072769/alstm_phase2_evidence/native_seed_20261123/seeded.yaml")
SEQ = (800, 20, 64)
PARAMS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def raw(t):
    return t.detach().cpu().contiguous()

def fingerprint(t):
    return sha(raw(t).numpy().tobytes())

def report(key, value):
    print("RESULT", key, json.dumps(value, separators=(",", ":"), allow_nan=False), flush=True)

def state(net):
    fields = {key: {n: [str(v.dtype), list(v.shape), fingerprint(v)] for n, v in items}
              for key, items in (("parameters", net.named_parameters()), ("buffers", net.named_buffers()))}
    return sha(json.dumps(fields, sort_keys=True).encode())

def decompose(gru, x, initial, fused):
    last, sequences, tapes = [], [], []
    for layer, h in enumerate(initial.unbind()):
        wi, wh, bi, bh = (getattr(gru, f"{key}_l{layer}") for key in PARAMS)
        with record_function(f"alstm_l{layer}_input_projection"):
            gates = F.linear(x, wi, None if fused else bi)
        history, states, recurrent_tape = [], [], []
        for step in range(20):
            with record_function(f"alstm_l{layer}_recurrent_projection"):
                recurrent = F.linear(h, wh, None if fused else bh)
            states.append(h)
            recurrent_tape.append(recurrent)
            if fused:
                h, _ = torch.ops.aten._thnn_fused_gru_cell(gates[:, step], recurrent, h, bi, bh)
            else:
                ir, iz, inn = gates[:, step].chunk(3, 1)
                hr, hz, hn = recurrent.chunk(3, 1)
                r = torch.sigmoid(ir + hr)
                z = torch.sigmoid(iz + hz)
                h = (1 - z) * torch.tanh(inn + r * hn) + z * h
            history.append(h)
        tapes.append((x, gates, states, recurrent_tape))
        x = torch.stack(history, 1)
        sequences.append(x)
        last.append(h)
    return x, torch.stack(last), sequences[0], tapes

def stats(a, b):
    delta = b.double() - a.double()
    return [int((a.view(torch.int32) != b.view(torch.int32)).sum()),
            float(delta.square().mean().sqrt()), float(delta.abs().max())]

def arm(name, net, genuine_x, initial, upstream, witness, external_params):
    gru = net.rnn
    x = genuine_x.detach().requires_grad_(True)
    h0 = initial.detach().requires_grad_(True)
    parameters = dict(gru.named_parameters())
    before = tuple(map(fingerprint, (x, h0, upstream)))
    layer0, tapes = None, []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        if name == "A":
            out, last = gru(x, h0)
        else:
            out, last, layer0, tapes = decompose(gru, x, h0, fused=name == "C")
        with record_function("alstm_fixed_u_vjp"):
            tape_inputs = [t for _, gates, _, recurrent in tapes for t in (gates, *recurrent)]
            dx, dh0, *all_grads = torch.autograd.grad(out, (x, h0, *parameters.values(), *tape_inputs), upstream)
            grads, tape_grads = all_grads[:len(parameters)], all_grads[len(parameters):]
        with record_function("alstm_external_vjp"):
            external = torch.autograd.grad(genuine_x, external_params, dx, retain_graph=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(WORK / f"{name}_trace.json"))
    events = prof.events()
    names = {e.name for e in events}
    assert any(str(e.device_type).endswith(".CUDA") for e in events)
    if name == "A":
        assert {"aten::_cudnn_rnn", "aten::_cudnn_rnn_backward"} <= names
        assert fingerprint(out) == fingerprint(witness[0]) and fingerprint(last) == fingerprint(witness[1])
    if name == "C":
        assert "aten::_thnn_fused_gru_cell" in names and any("fused_gru_cell_backward" in n for n in names)
    assert before == tuple(map(fingerprint, (x, h0, upstream)))
    observed = {"H": out, "h_n": last, "dX": dx, "dh0": dh0,
                "d_external_weight": external[0], "d_external_bias": external[1],
                **{f"d_{k}": g for k, g in zip(parameters, grads)}}
    if layer0 is not None:
        observed["H0"] = layer0
        for layer, (layer_x, _, states, _) in enumerate(tapes):
            offset = layer * 21
            input_grad = tape_grads[offset]
            recurrent_grad = torch.stack(tape_grads[offset + 1:offset + 21], 1)
            for kind, operand, g in (("ih", layer_x, input_grad),
                                      ("hh", torch.stack(states, 1), recurrent_grad)):
                # Diagnostic alternative order on each arm's actual operands. Never an A0 internal observation.
                with torch.no_grad():
                    partials = torch.bmm(g.transpose(0, 1).transpose(1, 2), operand.transpose(0, 1))
                    stepwise_dw = partials.sum(dim=0)
                    actual_dw = observed[f"d_weight_{kind}_l{layer}"]
                observed[f"G_{kind}_l{layer}"] = g
                report("decomposed_reduction", [name, layer, kind, stats(raw(actual_dw), raw(stepwise_dw))])
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in observed.values())
    observed = {k: raw(v) for k, v in observed.items()}
    torch.save(observed, WORK / f"{name}_local.pt")
    report("sha", [name, {k: fingerprint(v) for k, v in observed.items()}])
    dispatch = {}
    for e in events:
        if e.name not in ("aten::mm", "aten::addmm") or not e.kernels:
            continue
        parent = e.cpu_parent
        while parent is not None and not parent.name.startswith("alstm_"):
            parent = parent.cpu_parent
        if parent is None:
            continue
        entry = [e.name, e.input_shapes, [kernel.name for kernel in e.kernels]]
        group = dispatch.setdefault(parent.name, [])
        if entry not in group:
            group.append(entry)
    (WORK / f"{name}_dispatch.json").write_text(json.dumps(dispatch))
    if name == "A":
        report("native_kernel_families", sorted({
            token for e in events if str(e.device_type).endswith(".CUDA")
            for token in ("persistRNN", "RNN_blockPersist", "sgemm", "tensorop", "splitK")
            if token.lower() in e.name.lower()
        }))
    report("input_dispatch", [name, {k: v for k, v in dispatch.items() if k.endswith("input_projection")}])
    return observed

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
        initial_state = state(net)
        assert initial_state == "2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3"
        projection = net.net.fc_in
        assert isinstance(projection, torch.nn.Linear) and isinstance(net.net.act, torch.nn.Tanh)
        external_params = (projection.weight, projection.bias)
        named = dict(net.named_parameters())
        assert external_params[0] is named["net.fc_in.weight"]
        assert external_params[1] is named["net.fc_in.bias"]
        assert projection.weight.shape == (64, 20) and projection.bias.shape == (64,)
        assert all(param.requires_grad for param in external_params)
        data, weight = next(iter(loader))
        assert [fingerprint(v) for v in (data, weight)] == [
            "4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400",
            "e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c"]
        taps = []
        hook = net.rnn.register_forward_hook(lambda _, args, result: taps.append((args, result)))
        try:
            prediction = net(data[:, :, :-1].to(model.device).float())
        finally:
            hook.remove()
        (args, witness), = taps
        x = args[0]
        assert x.shape == witness[0].shape == SEQ and x.dtype == torch.float32
        loss = model.loss_fn(prediction, data[:, -1, -1].to(model.device), weight.to(model.device))
        upstream, = torch.autograd.grad(loss, witness[0], retain_graph=True)
        assert upstream.shape == SEQ and torch.isfinite(upstream).all() and torch.count_nonzero(upstream)
        upstream = upstream.detach()
        h0 = args[1] if len(args) > 1 and args[1] is not None else x.new_zeros(2, SEQ[0], SEQ[2])
        assert h0.shape == (2, 800, 64)
        report("identity", dict(a0="6a6385578a6b46b69c3ddfed80dcbd58", state=initial_state, x=fingerprint(x),
                                x_stride=x.stride(), h0=fingerprint(h0), u=fingerprint(upstream), u_stride=upstream.stride(),
                                loss=float(loss.detach()), lease_seed=20261123, tf32=[True, True]))
        arms = {name: arm(name, net, x, h0, upstream, witness, external_params) for name in "ABC"}
        for left, right in ("AB", "AC", "BC"):
            a, b = arms[left], arms[right]
            report("compare", [left + right, {k: stats(a[k], b[k]) for k in a.keys() & b.keys()}])
            for key in ("H", "H0"):
                if key in a and key in b:
                    counts = [stats(a[key][:, i], b[key][:, i])[0] for i in range(20)]
                    report("time", [left + right, key, next((i for i, n in enumerate(counts) if n), None), counts])
        assert state(net) == initial_state and not model.train_optimizer.state
        assert all(p.grad is None for p in net.parameters())
        report("complete", dict(updates=0, native_bias_placement="UNKNOWN", native_layer0="UNKNOWN",
                                native_internal_time_reduction="UNKNOWN", stats=["bit_diff", "rms", "max_abs"]))
        raise Complete

    model.train_epoch = first
    try:
        model.fit(dataset)
    except Complete:
        return
    raise RuntimeError("Frozen loader did not enter the first training batch")

if __name__ == "__main__":
    main()
