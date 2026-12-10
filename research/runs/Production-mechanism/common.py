"""Controlled diagnostic tensors from common initial ALSTM + real first test batch.
CPU FP64 construction is diagnostic only; hashes must match across hosts.
"""
import torch,hashlib,json
from torch.nn import functional as F
tensor_sha=lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def build_common(raw,cls):
    assert raw.device.type=='cpu' and raw.dtype==torch.float32 and tuple(raw.shape)==(800,20,20)
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;torch.manual_seed(20261123)
    n=cls(d_feat=20,hidden_size=64,num_layers=2,dropout=0.,rnn_type='GRU').eval()
    parts={k:{a:[str(b.dtype),list(b.shape),tensor_sha(b)] for a,b in seq} for k,seq in [('parameters',n.named_parameters()),('buffers',n.named_buffers())]}
    assert hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    n=n.double()
    with torch.no_grad():
        h=n.rnn(n.net(raw.double()))[0].float().contiguous();s=n.att_net[:-1](h.double()).float().contiguous();p=s.double().softmax(1).float().contiguous()
        weighted=(h*p).double().sum(1);z=torch.cat((h[:,-1],weighted.float()),1).contiguous();w=n.fc_out.weight.float().contiguous();b=n.fc_out.bias.float().contiguous()
        refs={'softmax':s.double().softmax(1),'weighted':weighted,'readout':F.linear(z.double(),w.double(),b.double())}
    return {'raw':raw,'H':h,'S':s,'P':p,'Z':z,'W':w,'b':b},refs
