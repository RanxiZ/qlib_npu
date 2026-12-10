import sys
from head_candidate import forward
from qlib.contrib.model.GRU_NPU import GRUNPUModel,rnn_forward
from npu_protocol_c import worker

def candidate(model,x):
    h=rnn_forward(model.rnn,x)[:,-1,:]
    return forward(model.fc_out,h).squeeze(-1)

GRUNPUModel.forward=candidate
worker()
