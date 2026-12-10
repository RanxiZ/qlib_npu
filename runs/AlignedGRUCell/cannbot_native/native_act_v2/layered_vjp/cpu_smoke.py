"""Exercise the actual full-sized model wiring with a CPU reset-after cell."""
from unittest.mock import patch

import torch
from torch.nn import functional as F

from l1_dw_integration import run_layer, rna_dw


def cell(i, h, previous, bi, bh):
    ir, iz, inn = (i + bi).chunk(3, -1)
    hr, hz, hn = (h + bh).chunk(3, -1)
    reset, update = (ir + hr).sigmoid(), (iz + hz).sigmoid()
    candidate = (inn + reset * hn).tanh()
    return ((1 - update) * candidate + update * previous), None


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261123)
    x = torch.randn(800, 20, 64).requires_grad_()
    wi, wh = [(torch.randn(192, 64) * .03).requires_grad_() for _ in range(2)]
    bi, bh = [(torch.randn(192) * .03).requires_grad_() for _ in range(2)]

    def baseline(x, wi, wh, bi, bh):
        prev = x.new_zeros(800, 64)
        states = []
        for g in F.linear(x, wi).unbind(1):
            prev, _ = cell(g, F.linear(prev, wh), prev, bi, bh)
            states.append(prev)
        return torch.stack(states, dim=1)

    def check(compute):
        with patch.object(torch.ops.aten, "_thnn_fused_gru_cell", cell):
            return run_layer(x, wi, wh, bi, bh, baseline=baseline, compute=compute)

    ref = baseline(x, wi, wh, bi, bh)
    args = (x, wi, wh, bi, bh)
    upstream = torch.randn_like(ref) * .01
    ref_grads = torch.autograd.grad(ref, args, upstream)
    for convert in (False, True):
        def compute(s, g):
            return rna_dw(s, g) if convert else g.T @ s
        candidate = check(compute)
        assert torch.equal(ref, candidate)
        grads = torch.autograd.grad(candidate, args, upstream)
        assert all(torch.isfinite(t).all() for t in grads)
        for ix in (0, 3, 4):
            torch.testing.assert_close(ref_grads[ix], grads[ix], rtol=0, atol=0)
        if convert:
            assert all(not torch.equal(ref_grads[ix], grads[ix]) for ix in (1, 2))
        else:
            for ix in (1, 2):
                torch.testing.assert_close(ref_grads[ix], grads[ix], rtol=1e-3, atol=1e-5)
    print("CPU_WIRING_OK shape=800x20x64 unchanged=forward,dX,db changed=L1_dW")


if __name__ == "__main__":
    main()
