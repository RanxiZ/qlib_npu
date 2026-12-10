"""Real model operands and a portable same-input witness, no model fitting."""
import ctypes
import json
from pathlib import Path
import statistics
import time

import pandas as pd
import qlib
import torch
import torch_npu
from qlib.contrib.model.GRU_NPU import GRU_NPU
from qlib.contrib.model.infer_utils import to_infer_device
from qlib.utils import init_instance_by_config
from ruamel.yaml import YAML

import cell
from witness import compact, controlled, fingerprint, native

ROOT = Path("/workspace/gru_alignment")
SNAPSHOT = ROOT/"gspec16_trainonly"
KEY = "de447b0b0e1f415989dd434e26eaaba1"

def stat(t,ref):
    d = (t.detach().cpu().double()-ref.detach().cpu().double()).abs().flatten()
    return dict(max=d.max().item(),rms=d.square().mean().sqrt().item(),p99=d.quantile(.99).item(),
                sha=fingerprint(t), unequal=int((d!=0).sum()))


def oracle(args,dy):
    i,g,h,bi,bg = (x.detach().cpu().double().requires_grad_() for x in args)
    ir,iz,inn = (i+bi).chunk(3,1)
    hr,hz,hn = (g+bg).chunk(3,1)
    r,z = (ir+hr).sigmoid(),(iz+hz).sigmoid()
    n = (inn+r*hn).tanh()
    y = n+z*(h-n)
    return y,torch.cat((r,z,n,h,hn),dim=1),*torch.autograd.grad(y,(i,g,h,bi,bg),dy.cpu().double())


def latency(fn):
    for _ in range(8):
        fn()
    samples = []
    for _ in range(7):
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(25):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns()-start)/25000)
    return statistics.median(samples)


def inspect_pair(name, args, dy, points=False):
    base = native(args,dy)
    y,s = cell.forward(*args)
    candidate = (y,s,*cell.backward(dy,s))
    ref = oracle(args,dy)
    # NPU fused workspace is opaque. Compare only externally observable tensors.
    selected = (0,2,3,4,5,6)
    keys = ("y","di","dg","dh","dbi","dbg")
    for i in selected:
        assert torch.isfinite(candidate[i]).all() and torch.isfinite(base[i]).all()
        torch.testing.assert_close(candidate[i].cpu().double(),ref[i],rtol=5e-5,atol=3e-6)
    leaves = tuple(x.detach().requires_grad_() for x in args)
    explicit = cell.AlignedGRUCell.apply(*leaves)
    autodiff = torch.autograd.grad(explicit,leaves,dy)
    assert all(torch.equal(a,b) for a,b in zip(autodiff,candidate[2:]))
    def complete():
        v = tuple(x.detach().requires_grad_() for x in args)
        y = cell.AlignedGRUCell.apply(*v)
        return y, torch.autograd.grad(y,v,dy)
    record = dict(case=name,rows=len(dy),inputs=[fingerprint(t) for t in (*args,dy)],
        reference="FP64 mathematical reset-after",
        native={k:stat(base[i],ref[i]) for k,i in zip(keys,selected)},
        aligned={k:stat(candidate[i],ref[i]) for k,i in zip(keys,selected)},
        aligned_vs_npu={k:stat(candidate[i],base[i]) for k,i in zip(keys,selected)},
        aligned_workspace=stat(s,ref[1]),
        us=dict(native_forward=latency(lambda:torch.ops.aten._thnn_fused_gru_cell(*args)),
                aligned_forward=latency(lambda:cell.forward(*args)),
                native_forward_backward=latency(lambda:native(args,dy)),
                aligned_forward_backward=latency(complete)))
    r,z,n,prev,_ = s.cpu().chunk(5, dim=1)
    libm = ctypes.CDLL("libm.so.6")
    fma = libm.fmaf
    fma.argtypes = [ctypes.c_float]*3
    fma.restype = ctypes.c_float
    ids = torch.linspace(0, y.numel()-1, 1024, dtype=torch.long)
    fma_ref = torch.tensor([fma(a,b,c) for a,b,c in zip(z.flatten()[ids].tolist(),
         (prev-n).flatten()[ids].tolist(),n.flatten()[ids].tolist())],dtype=torch.float32)
    record["strict_writeback_1024"] = stat(y.cpu().flatten()[ids],fma_ref)
    if points:
        record["portable_points"] = dict(aligned=compact(candidate),native=compact([base[i] for i in selected]))
    print("RESULT",json.dumps(record,allow_nan=False),flush=True)


def make_real(x,layer):
    with torch.no_grad():
        old = torch.npu.matmul.allow_hf32
        try:
            wi, wh, bi, bg = (getattr(layer,k+"_l0").detach() for k in
                               ("weight_ih","weight_hh","bias_ih","bias_hh"))
            h = x.new_zeros(len(x),64)
            torch.npu.matmul.allow_hf32 = False
            ig = cell.projection(x[:,:2],wi)
            torch.npu.matmul.allow_hf32 = True
            h0 = cell.projection(h,wh)
            torch.npu.matmul.allow_hf32 = False
            h,_ = torch.ops.aten._thnn_fused_gru_cell(ig[:,0],h0,h,bi,bg)
            torch.npu.matmul.allow_hf32 = True
            hg = cell.projection(h,wh)
            args = (ig[:,1],hg,h,bi,bg)
        finally:
            torch.npu.matmul.allow_hf32 = old
    # Deterministic upstream shared by all arms.
    dy = controlled(len(x))[-1].npu()
    return args,dy


def main():
    torch.set_num_threads(1)
    print("ENV",torch.__version__,torch_npu.__version__,torch.npu.get_device_name(0),flush=True)
    for rows in (800,16000,5207):
        v = [t.npu() for t in controlled(rows)]
        inspect_pair("portable",v[:5],v[-1],points=True)
    cfg = YAML(typ="safe").load(ROOT/"GRU-N01_qf3bn2t1/npu.yaml")
    qlib.init(**cfg["qlib_init"])
    ds = init_instance_by_config(cfg["task"]["dataset"])
    checkpoint, = SNAPSHOT.glob(f"mlruns/*/{KEY}/artifacts/params.pkl")
    import hashlib
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == "ef1129cde5865133bb86ba205e1179a96a6288fd3fc26276a4ea45d1088c67c0"
    wrapper = pd.read_pickle(checkpoint)
    assert isinstance(wrapper,GRU_NPU)
    net = wrapper.GRU_model.npu().eval()
    x = torch.load(ROOT/"cube_math_U0WX2Q/operands.pt",weights_only=True)["X"]
    assert fingerprint(x) == "598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5"
    inspect_pair("real_train_X_fixed_dy",*make_real(x.npu(),net.rnn))
    test = ds.prepare("test",col_set=["feature","label"],data_key="infer")
    test.config(fillna_type="ffill+bfill")
    assert len(test)==261207
    for start,count in ((0,16000),(256000,5207)):
        import numpy as np
        x = to_infer_device(test[np.arange(start,start+count)][:,:,:-1],torch.device("npu:0"))
        inspect_pair("real_infer_X_fixed_dy",*make_real(x,net.rnn))
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
