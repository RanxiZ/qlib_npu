"""Model wiring of mature RNA/matmul. No custom arithmetic/device kernel."""
import torch
from torch.nn import functional as F
from mature_l1_dw import l1_dw
from l1_input_rna import l1_training_projection

class _Observe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projection, anchor, role, index):
        ctx.role, ctx.index = role, index
        return projection.view_as(projection)
    @staticmethod
    def backward(ctx, grad):
        ctx.role.record(ctx.index, grad)
        # A separate zero-valued dependency orders the leaf hook after all taps.
        return grad, grad.new_zeros(()), None, None

class Role:
    def __init__(self, name, weight, *, convert=True):
        self.name, self.sources, self.grads = name, [], {}
        self.convert, self.output = convert, None
        self.anchor = weight.sum() * 0
        self.handle = weight.register_hook(self.replace)
    def attach(self, projection, source):
        i=len(self.sources); self.sources.append(source.detach())
        return _Observe.apply(projection, self.anchor, self, i)
    def record(self, index, grad):
        if index in self.grads: raise RuntimeError('Reused backward role')
        self.grads[index]=grad.detach()
    def operands(self):
        if len(self.grads)!=len(self.sources): raise RuntimeError('Incomplete projection adjoints')
        if len(self.sources)==1:
            x=self.sources[0].transpose(0,1).reshape(-1,64)
            g=self.grads[0].transpose(0,1).reshape(-1,192)
        else:
            x=torch.cat(self.sources,0)
            g=torch.cat([self.grads[i] for i in range(len(self.sources))],0)
        return x,g
    def replace(self, original):
        if self.output is not None: raise RuntimeError('Weight gradient returned twice')
        if torch.count_nonzero(original).item(): raise RuntimeError('Original dW path not blocked')
        x,g=self.operands()
        self.output=l1_dw(x,g,convert=self.convert)
        return self.output
    def close(self): self.handle.remove()

def ordinary_cell(i,g,h,bi,bh):
    ir,iz,inn=(i+bi).chunk(3,1);hr,hz,hn=(g+bh).chunk(3,1)
    r,z=torch.sigmoid(ir+hr),torch.sigmoid(iz+hz)
    return (1-z)*torch.tanh(inn+r*hn)+z*h

def run_layer(x,wi,wh,bi,bh,*,cell,roles,convert=True,h0=None):
    if tuple(x.shape)!=(800,20,64): raise ValueError('Only frozen production training shape')
    ri=Role('rnn.weight_ih_l1',wi,convert=convert)
    rh=Role('rnn.weight_hh_l1',wh,convert=convert)
    roles.extend([ri,rh])
    gates=ri.attach(l1_training_projection(x,wi.detach()),x)
    h=x.new_zeros(800,64) if h0 is None else h0
    states=[]
    for g in gates.unbind(1):
        recurrent=rh.attach(F.linear(h,wh.detach()),h)
        h=cell(g,recurrent,h,bi,bh);states.append(h)
    return torch.stack(states,1)
