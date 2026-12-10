"""Reconstruct a fixed FP32 GRU saved state and observe only the backward pass."""
import argparse
from array import array
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

WIDTH = 64
ROWS = 800
NAMES = ("di", "dg", "dh", "dbi", "dbg")
ARMS = ("r", "z", "n", "h_prev", "hn_bias")


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def operands():
    """Independent bounded dyadic inputs, including both gate endpoints."""
    if sys.byteorder != "little":
        raise RuntimeError("the frozen witness uses little-endian FP32")
    saved, dy = array("f"), array("f")
    for row in range(ROWS):
        for slot in range(len(ARMS)):
            for col in range(WIDTH):
                k = row * WIDTH + col
                if slot < 2:
                    value = ((k * (63 + 18 * slot) + (k // 73) * 129 + 991 * slot) % 1025) / 1024
                else:
                    value = ((k * (51 + 12 * slot) + (k // 43) * 91 + 790 * slot) % 2049 - 1024) / 1024
                saved.append(value)
        for col in range(WIDTH):
            k = row * WIDTH + col
            dy.append(((k * 131 + (k // 31) * 73 + 59) % 4093 - 2046) / 8192)
    return saved, dy


def operand_identity(saved, dy):
    return {
        "saved": {"sha": digest(saved), "shape": [ROWS, 5 * WIDTH], "stride": [5 * WIDTH, 1]},
        "dy": {"sha": digest(dy), "shape": [ROWS, WIDTH], "stride": [WIDTH, 1]},
    }


def tensor_bits(torch, value):
    raw = value.detach().cpu().contiguous().view(torch.int32).flatten()
    return raw, digest(raw.numpy().tobytes())


def compact(torch, tensor):
    bits, sha = tensor_bits(torch, tensor)
    positions = [i * (len(bits) - 1) // 31 for i in range(32)]
    return {"sha": sha, "shape": list(tensor.shape), "positions": positions,
            "fp32_bits": bits[positions].tolist()}


def launch_cuda(torch, dy, saved):
    from torch.profiler import profile, ProfilerActivity

    if torch.__version__ != "2.10.0a0+b4e4ee81d3.nv25.12" or torch.version.cuda != "13.1":
        raise ValueError("CUDA torch build does not match frozen reference")
    if "A100" not in torch.cuda.get_device_name(dy.device):
        raise ValueError("witness is assigned to A100")
    op = torch.ops.aten._thnn_fused_gru_cell_backward.default
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = op(dy, saved, True)
        torch.cuda.synchronize()
    kernels = sorted({x.name for x in prof.events() if str(x.device_type).endswith(".CUDA")})
    if not any("gru_cell_backward<float, float, int, 1>" in x for x in kernels):
        raise ValueError("CUDA backward kernel identity was not observed")
    return result, {"op": str(op._schema), "kernels": kernels}


def launch_npu(torch, dy, saved, wrapper):
    wrapper = wrapper.resolve()
    sys.path.insert(0, str(wrapper.parent))
    spec = importlib.util.spec_from_file_location("shared_gru_vjp", wrapper)
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    # The frozen wrapper ordinarily initializes the library from forward().
    cell._lib = cell._library()
    result = cell.backward(dy, saved)
    torch.npu.synchronize()
    return result, {"wrapper_sha": digest(wrapper.read_bytes()),
                    "library_sha": digest(wrapper.with_name("libaligned_gru.so").read_bytes())}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("backend", choices=("identity", "cuda", "npu"))
    cli.add_argument("--wrapper", type=Path)
    args = cli.parse_args()
    if (args.backend == "npu") != (args.wrapper is not None):
        cli.error("--wrapper is required only for the npu backend")
    saved, dy = operands()
    identity = operand_identity(saved, dy)
    if args.backend == "identity":
        print(json.dumps(identity, sort_keys=True))
        return
    if os.environ.get("MODEL_DEVICE_QUEUE_OWNER") != "GRU":
        raise SystemExit("device execution requires the GRU shared FIFO lease")
    import torch

    if args.backend == "npu":
        import torch_npu

        if torch_npu.__version__ != "2.10.0.post4" or "950PR" not in torch.npu.get_device_name(0):
            raise ValueError("NPU environment does not match frozen reference")
    torch.set_num_threads(1)
    device = torch.device(f"{args.backend}:0")
    saved_dev, dy_dev = [torch.frombuffer(x, dtype=torch.float32).reshape(*identity[key]["shape"]).to(device)
                         for key, x in (("saved", saved), ("dy", dy))]
    for key, tensor in (("saved", saved_dev), ("dy", dy_dev)):
        assert list(tensor.stride()) == identity[key]["stride"]
        assert tensor_bits(torch, tensor)[1] == identity[key]["sha"]
    if args.backend == "cuda":
        outputs, dispatch = launch_cuda(torch, dy_dev, saved_dev)
    else:
        outputs, dispatch = launch_npu(torch, dy_dev, saved_dev, args.wrapper)
    shapes = [(ROWS, 3 * WIDTH), (ROWS, 3 * WIDTH), (ROWS, WIDTH), (3 * WIDTH,), (3 * WIDTH,)]
    assert len(outputs) == len(NAMES)
    for out, shape in zip(outputs, shapes):
        assert tuple(out.shape) == shape and out.dtype == torch.float32
        assert torch.isfinite(out).all().item()
    print(json.dumps({"backend": args.backend, "inputs": identity, "dispatch": dispatch,
                      "outputs": dict(zip(NAMES, [compact(torch, value) for value in outputs]))},
                     separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
