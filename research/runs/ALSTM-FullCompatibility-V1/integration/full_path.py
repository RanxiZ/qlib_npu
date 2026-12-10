"""ALSTM isolated training path; restore original dispatch after each full step."""
from contextlib import contextmanager
from linked_layer import run_layer

@contextmanager
def install(step,cell,audits):
    original=step.path
    @contextmanager
    def path(net,arm,observe=None):
        if arm!='fullcompat_v1': raise ValueError('Only one linked candidate')
        old=step.npu_rnn.gru_layer_forward
        roles=[]
        def layer(x,wi,wh,bi,bh):
            if wi is net.rnn.weight_ih_l1:
                out=run_layer(x,wi,wh,bi,bh,cell=cell.AlignedGRUCell.apply,roles=roles)
            elif wi is net.rnn.weight_ih_l0:
                try:
                    step.torch.npu.matmul.allow_hf32=True
                    gates=step.F.linear(x,wi)
                finally: step.torch.npu.matmul.allow_hf32=False
                h=x.new_zeros(800,64);states=[]
                for g in gates.unbind(1):
                    h=cell.AlignedGRUCell.apply(g,step.F.linear(h,wh),h,bi,bh);states.append(h)
                out=step.torch.stack(states,1)
            else:raise ValueError('Unexpected layer/parameter identity')
            if observe is not None:observe(out,x)
            return out
        policy=step.torch.npu.matmul
        assert not policy.allow_hf32 and policy.cube_math_type is None
        step.npu_rnn.gru_layer_forward=layer
        try:
            yield
            assert len(roles)==2 and all(r.output is not None for r in roles)
            audits.append(roles)
        finally:
            for r in roles:r.close()
            step.npu_rnn.gru_layer_forward=old
            assert not policy.allow_hf32 and policy.cube_math_type is None
    step.path=path
    try:yield
    finally:step.path=original
