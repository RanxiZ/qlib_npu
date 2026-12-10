"""Time-major weighted-sum prototype; activation values/parameters unchanged.
Not a promoted repair before native layout and same-operand evidence.
"""
from contextlib import contextmanager
import torch
from qlib.contrib.model.npu_rnn import rnn_forward

def time_major_weighted(h,p):
    assert h.ndim==p.ndim==3 and h.shape[1:]==(20,64) and p.shape[1:]==(20,1)
    return (h.transpose(0,1).contiguous()*p.transpose(0,1).contiguous()).sum(dim=0)

@contextmanager
def production_time_major_attention(net):
    original=net.forward
    def forward(x):
        h=rnn_forward(net.rnn,net.net(x))
        p=net.att_net(h)
        return net.fc_out(torch.cat((h[:,-1,:],time_major_weighted(h,p)),dim=1))[...,0]
    net.forward=forward
    try:yield
    finally:net.forward=original
