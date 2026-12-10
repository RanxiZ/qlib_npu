"""Two original train_epoch updates, with only the shared cell changed."""
import copy
import hashlib
import importlib.util
import inspect
from itertools import islice
import json
from pathlib import Path
import random
import sys
import time
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import qlib
import torch
import torch_npu
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.model import npu_rnn
from candidates import mixed_fused_layer

sys.path.insert(0, str(Path("native_bias").resolve()))
from cell import AlignedGRUCell

ROOT = Path("/workspace/gru_alignment")
CONFIG = ROOT / "GRU-N01_qf3bn2t1/npu.yaml"
INITIAL = "b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a"
FIRST_BATCH = "598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_frozen_model():
    source = Path("frozen_qlib/GRU_NPU.py").resolve()
    assert sha(source.read_bytes()) == "c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594"
    name = "qlib.contrib.model.GRU_NPU"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.GRU_NPU


def digest(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


def initial(net):
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode() + bytes(1) + value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng():
    return random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state(), torch.npu.get_rng_state()


def set_rng(s):
    random.setstate(s[0])
    np.random.set_state(s[1])
    torch.set_rng_state(s[2])
    torch.npu.set_rng_state(s[3])


def same_rng(left, right):
    return (left[0] == right[0] and left[1][0] == right[1][0]
            and np.array_equal(left[1][1], right[1][1]) and left[1][2:] == right[1][2:]
            and all(torch.equal(a, b) for a, b in zip(left[2:], right[2:])))


def cell_override(*args):
    return AlignedGRUCell.apply(*args), None


class TwoStepsComplete(Exception):
    pass


def step(model, batch, arm, train_epoch):
    opt = model.train_optimizer
    net = model.GRU_model
    raw, clipped, sequences, predictions = {}, {}, [], []
    params = dict(net.named_parameters())
    handles = [p.register_hook(lambda grad, name=name: raw.update({name: grad.detach().clone()}))
               for name, p in params.items()]
    handles.append(opt.register_step_pre_hook(lambda *_: clipped.update(
        {name: p.grad.detach().clone() for name, p in params.items()})))
    handles.append(net.register_forward_hook(lambda _, __, output: predictions.append(output.detach())))

    def layer(*args, **kwargs):
        output = mixed_fused_layer(*args, **kwargs)
        sequences.append(output.detach())
        return output

    override = patch.object(torch.ops.aten, "_thnn_fused_gru_cell", cell_override) if arm == 1 else nullcontext()
    torch.npu.synchronize()
    start = time.perf_counter()
    try:
        with patch.object(npu_rnn, "gru_layer_forward", layer), override:
            train_epoch(model, [batch])
        torch.npu.synchronize()
        seconds = time.perf_counter() - start
    finally:
        for h in handles:
            h.remove()
    assert not torch.npu.matmul.allow_hf32 and len(sequences) == 2 and len(predictions) == 1
    assert all(tuple(x.shape) == (800, 20, 64) for x in sequences)
    assert set(params) == set(raw) == set(clipped)
    tensors = {"y": predictions[0], **{f"sequence/{i}": x for i, x in enumerate(sequences)}}
    adam_steps = {}
    for name, p in params.items():
        state = opt.state[p]
        adam_steps[name] = state["step"].item()
        tensors.update({f"raw/{name}": raw[name], f"clip/{name}": clipped[name],
                        f"m/{name}": state["exp_avg"], f"v/{name}": state["exp_avg_sq"],
                        f"param/{name}": p.detach()})
    assert all(torch.isfinite(v).all().item() for v in tensors.values())
    return tensors, seconds, adam_steps


def main():
    assert sha(CONFIG.read_bytes()) == "26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5"
    assert sha(Path(inspect.getfile(npu_rnn.gru_layer_forward)).read_bytes()) == "c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb"
    frozen_model = load_frozen_model()
    conf = YAML(typ="safe").load(CONFIG)
    qlib.init(**conf["qlib_init"])
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model = init_instance_by_config(conf["task"]["model"])
    dataset = init_instance_by_config(conf["task"]["dataset"])
    assert type(model) is frozen_model
    assert model.seed == 20261123 and model.batch_size == 800
    assert initial(model.GRU_model) == INITIAL and not model.train_optimizer.state
    train_epoch = type(model).train_epoch

    def audit(loader):
        arms = []
        for _ in range(2):
            # Qlib's serialization-based copy drops private runtime flags.
            arm = object.__new__(type(model))
            vars(arm).update(vars(model))
            arm.GRU_model = copy.deepcopy(model.GRU_model)
            arm.train_optimizer = torch.optim.Adam(arm.GRU_model.parameters(), **model.train_optimizer.defaults)
            assert initial(arm.GRU_model) == INITIAL and not arm.train_optimizer.state
            assert arm._backend_confirmed is False
            arms.append(arm)
        print("GRU_NATIVE_ACT_REAL_STEPS_BEGIN", flush=True)
        for number, batch in enumerate(islice(loader, 2), 1):
            features = digest(batch[0][:, :, :-1].float().contiguous())
            if number == 1:
                assert features == FIRST_BATCH
            start_rng = rng()
            states = []
            for arm_id, arm in enumerate(arms):
                set_rng(start_rng)
                states.append(step(arm, batch, arm_id, train_epoch))
                if arm_id == 0:
                    baseline_rng = rng()
                else:
                    assert same_rng(baseline_rng, rng())
            ref, t0, s0 = states[0]
            new, t1, s1 = states[1]
            assert s0 == s1 and set(s0.values()) == {number}
            deltas = {}
            for name, actual in new.items():
                old = ref[name]
                diff = actual.detach().cpu().double() - old.detach().cpu().double()
                deltas[name] = {"baseline_sha": digest(old), "candidate_sha": digest(actual),
                                "rms": diff.square().mean().sqrt().item(), "max": diff.abs().max().item()}
            print(json.dumps({"step": number, "features": features, "rng_equal": True,
                              "adam_step": s1, "instrumented_step_s": [t0, t1], "tensors": deltas},
                             separators=(",", ":"), allow_nan=False), flush=True)
        assert number == 2
        print("GRU_NATIVE_ACT_REAL_STEPS_END", flush=True)
        raise TwoStepsComplete

    model.train_epoch = audit
    try:
        model.fit(dataset)
    except TwoStepsComplete:
        return
    raise RuntimeError("two-step verifier did not stop at the planned boundary")


if __name__ == "__main__":
    main()
