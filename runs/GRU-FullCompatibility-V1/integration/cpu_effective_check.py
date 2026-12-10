"""CPU wiring proof only, not A100 arithmetic or real-data validation."""
import copy
import json
from unittest.mock import patch
import torch
from torch.nn import functional as F
from effective_vjp import run_layer
from candidate import FullCompatibility
import real_candidate_steps  # import all production dependencies without executing main


def cell(i, g, h, bi, bh):
    ir, iz, inn = (i+bi).chunk(3,-1)
    gr, gz, gn = (g+bh).chunk(3,-1)
    r, z = (ir+gr).sigmoid(), (iz+gz).sigmoid()
    return (1-z)*(inn+r*gn).tanh()+z*h, None


def baseline(x, wi, wh, bi, bh):
    h=x.new_zeros(800,64); values=[]
    for i in F.linear(x,wi).unbind(1):
        h,_=cell(i,F.linear(h,wh),h,bi,bh);values.append(h)
    return torch.stack(values,1)


def main():
    torch.set_num_threads(1);torch.manual_seed(20261123)
    params=[torch.nn.Parameter(torch.randn(*shape)*.03) for shape in [(192,64),(192,64),(192,),(192,)]]
    opt=torch.optim.Adam(params,lr=.0002,foreach=False)
    expected=copy.deepcopy(params); refopt=torch.optim.Adam(expected,lr=.0002,foreach=False)
    # Ordinary gradient route must preserve the complete 20-step VJP.
    x0=torch.randn(800,20,64,requires_grad=True)
    u=torch.randn(800,20,64)*.01
    ref=baseline(x0,*params)
    refg=torch.autograd.grad(ref,(x0,*params),u)
    captured=[]
    def ordinary(s,g):
        assert s.shape==(16000,64) and g.shape==(16000,192)
        captured.append((s.detach(),g.detach()))
        return g.T@s
    with patch.object(torch.ops.aten,'_thnn_fused_gru_cell',cell):
        linked=run_layer(x0,*params,baseline=baseline,compute=ordinary)
        actual=torch.autograd.grad(linked,(x0,*params),u)
    assert torch.equal(ref,linked) and len(captured)==2
    for k in (0,3,4):
        torch.testing.assert_close(actual[k],refg[k],rtol=0,atol=0)
    for k in (1,2):
        torch.testing.assert_close(actual[k],refg[k],rtol=1e-3,atol=1e-5)
    assert bool(actual[0][:,0].abs().sum()>0) and bool(actual[0][:,-1].abs().sum()>0)
    steps=[]
    for number in (1,2):
        x=torch.randn(800,20,64,requires_grad=True)
        calls=[]
        # Inject distinguishable dW at each weight edge to detect addition to old dW.
        def compute(s,g):
            kind = 0 if torch.equal(s, x.detach().transpose(0,1).reshape(16000,64)) else 1
            v=torch.full((192,64),4. if kind==0 else -5.);calls.append((kind,v));return v
        with patch.object(torch.ops.aten,'_thnn_fused_gru_cell',cell):
            y=run_layer(x,*params,baseline=baseline,compute=compute)
            y.square().mean().backward()
        assert len(calls)==2
        for kind,p in enumerate(params[:2]):
            assert torch.equal(p.grad, next(v for k,v in calls if k==kind))
        assert not torch.equal(params[0].grad,params[1].grad)
        # Independent optimizer receives precisely the observed intended gradients.
        for p,q in zip(params,expected):q.grad=p.grad.clone()
        before=[p.detach().clone() for p in params]
        torch.nn.utils.clip_grad_value_(params,3.)
        torch.nn.utils.clip_grad_value_(expected,3.)
        opt.step();refopt.step()
        assert all(torch.equal(p,q) for p,q in zip(params,expected))
        assert all(torch.equal(opt.state[p][k],refopt.state[q][k]) for p,q in zip(params,expected) for k in ['exp_avg','exp_avg_sq','step'])
        assert all(not torch.equal(p,b) for p,b in zip(params,before))
        steps.append({'step':number,'weight_edges':len(calls),'exclusive_dw':True,'adam_independent_match':True})
        opt.zero_grad();refopt.zero_grad()
    assert not torch.npu.is_initialized()
    print(json.dumps({'scope':'CPU synthetic B800 T20 L1 wiring only','imports_passed':True,'forward_dx_db_exact':True,'time_rows_per_edge':16000,'steps':steps}))


if __name__=='__main__':main()
