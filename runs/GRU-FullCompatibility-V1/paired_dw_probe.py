"""Same-machine diagnostic bridge; no fused-cuDNN operand claim or model update."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
RNA_SOURCE = ROOT / 'AlignedGRUCell/cannbot_native/native_act_v2/layered_vjp/l1_dw_rna.py'
if not RNA_SOURCE.is_file():
    RNA_SOURCE = Path(__file__).with_name('l1_dw_rna.py')
SPEC = importlib.util.spec_from_file_location('isolated_l1_dw', RNA_SOURCE)
RNA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RNA)


def paired_capture(layer, x, weights, upstream):
    """Capture explicit-path operands, not native fused internal operands.

    weights = (wi, wh, bi, bh); layer must preserve the chosen forward policy.
    No backward replacement, optimizer update, RNG reset or tensor export.
    """
    from unittest.mock import patch
    from torch.nn import functional as F
    wi, wh, bi, bh = weights
    if x.shape != (800, 20, 64) or not x.requires_grad:
        raise ValueError('Expected live L1 B800 T20 graph input')
    original = F.linear
    captures = []
    def watched(a, w, *args, **kwargs):
        out = original(a, w, *args, **kwargs)
        if w is wi or w is wh:
            captures.append(('input' if w is wi else 'recurrent', a, out))
        return out
    with patch.object(F, 'linear', watched):
        y = layer(x, wi, wh, bi, bh)
    if [k for k, _, _ in captures].count('input') != 1 or [k for k, _, _ in captures].count('recurrent') != 20:
        raise RuntimeError('Unexpected projection graph: refuse inferred pairing')
    grads = torch.autograd.grad(y, [o for _, _, o in captures], upstream, retain_graph=True)
    result = {}
    for kind in ('input', 'recurrent'):
        rows = [(a, g) for (k, a, _), g in zip(captures, grads) if k == kind]
        if kind == 'input':
            a, g = rows[0]
            a = a.transpose(0, 1).reshape(16000, 64)
            g = g.transpose(0, 1).reshape(16000, 192)
        else:
            a = torch.cat([a for a, _ in rows], 0)
            g = torch.cat([g for _, g in rows], 0)
        result[kind] = {'source': a.detach(), 'gate_gradient': g.detach(),
                        'provenance': 'explicit_projection_autograd', 'row_order': 'time,batch'}
    return result


def compare(a, b):
    d = (b.double() - a.double()).abs().flatten()
    return {'mae': d.mean().item(), 'rms': d.square().mean().sqrt().item(),
            'max_abs': d.max().item(), 'p99': d.kthvalue((99*d.numel()+99)//100).values.item()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('local_operands', type=Path)
    args = p.parse_args()
    if os.environ.get('MODEL_DEVICE_QUEUE_OWNER') != 'GRU':
        raise RuntimeError('950PR shared FIFO GRU lease required')
    import torch_npu  # noqa: F401
    if torch.npu.matmul.allow_hf32 or torch.npu.matmul.cube_math_type is not None:
        raise RuntimeError('Require ordinary FP32 diagnostic GEMM policy')
    # This archive must originate and remain on this NPU machine.
    data = torch.load(args.local_operands, map_location='cpu', weights_only=True)
    if set(data) != {'input', 'recurrent'}:
        raise ValueError('Both L1 paths required')
    output = {}
    for kind, entry in data.items():
        if entry['provenance'] != 'explicit_projection_autograd' or entry['row_order'] != 'time,batch':
            raise ValueError('Unverified pairing/provenance')
        a, g = entry['source'], entry['gate_gradient']
        metadata = {'source_stride': list(a.stride()), 'gradient_stride': list(g.stride())}
        a, g = a.to('npu'), g.to('npu')
        if not bool(a.isfinite().all()) or not bool(g.isfinite().all()):
            raise ValueError('Nonfinite production operands')
        values, timing = {}, {}
        for convert in (False, True):
            torch.npu.synchronize()
            start = time.monotonic()
            values[convert] = RNA.l1_dw(a, g, convert=convert)
            torch.npu.synchronize()
            timing[str(convert)] = time.monotonic() - start
        output[kind] = dict(metadata, shape=list(values[True].shape), seconds_cold=timing,
                            rna_vs_fp32=compare(values[False], values[True]),
                            native_full_gemm_error='UNKNOWN', parameter_updates=0)
    print(json.dumps(output, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
