"""CPU A-E ordering and exact archived sequence collector reproduction."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
INT=ROOT/'GRU-FullCompatibility-V1/integration'
sys.path.insert(0,str(INT))
source=ROOT/'AlignedGRUCell/cannbot_native/native_act_v2/layered_vjp'
sys.path.append(str(source))
from effective_vjp import run_layer
from l1_dw_rna import l1_dw


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def reference(s,g):
    # Independent scalar bit rounding; inputs here are exactly representable dyadics.
    assert bool(((s*8).round()==s*8).all()) and bool(((g*8).round()==g*8).all())
    return g.T@s


def cell(i,g,h,bi,bh):
    ir,iz,inn=(i+bi).chunk(3,-1);gr,gz,gn=(g+bh).chunk(3,-1)
    r,z=(ir+gr).sigmoid(),(iz+gz).sigmoid()
    return (1-z)*(inn+r*gn).tanh()+z*h,None


def baseline(x,wi,wh,bi,bh):
    h=x.new_zeros(800,64);out=[]
    for i in F.linear(x,wi).unbind(1):
        h,_=cell(i,F.linear(h,wh),h,bi,bh);out.append(h)
    return torch.stack(out,1)


def audit(fn, fixtures, expected):
    records=[]
    for order in [('input',),('recurrent',),('input','recurrent'),('recurrent','input')]:
        held={}
        for role in order:
            out=fn(*fixtures[role]);held[role]=out
            assert torch.equal(out,expected[role]),('binding/return',role)
            for prior,value in held.items():assert torch.equal(value,expected[prior]),('overwrite',prior)
        if len(held)==2:
            assert held['input'].untyped_storage().data_ptr()!=held['recurrent'].untyped_storage().data_ptr(),'alias'
        records.append({'order':order,'pass':True})
    return records


def main():
    torch.set_num_threads(1);torch.manual_seed(20261123)
    fixtures={};expected={}
    for role,scale in [('input',1.),('recurrent',-2.)]:
        s=torch.zeros(16000,64);g=torch.zeros(16000,192)
        s[:8,0]=scale;g[:8,0]=.25;g[:8,1]=.125
        fixtures[role]=(s,g);expected[role]=reference(s,g)
    orders=audit(lambda s,g:l1_dw(s,g,convert=True),fixtures,expected)
    detected=[]
    shared=torch.empty(192,64)
    def overwrite(s,g):shared.copy_(reference(s,g));return shared
    for name,fn in [('shared_buffer',overwrite),('wrong_binding',lambda s,g:reference(*fixtures['input'])),('wrong_return',lambda s,g:reference(*fixtures['recurrent']))]:
        try:audit(fn,fixtures,expected)
        except AssertionError as e:detected.append({'fault':name,'detected':True,'reason':str(e)})
        else:raise AssertionError('missed '+name)
    # Execute the exact archived sequence() source, not a rewritten collector.
    tree=ast.parse((source/'npu_l1_dw_check.py').read_text())
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sequence')
    env=dict(torch=torch,F=F,patch=patch,PARAMS=('weight_ih','weight_hh','bias_ih','bias_hh'),
             harness=SimpleNamespace(digest=digest),time_major=lambda x:x.transpose(0,1).reshape(-1,x.shape[-1]))
    exec(compile(ast.Module(body=[func],type_ignores=[]),'archived_sequence','exec'),env)
    net=torch.nn.GRU(20,64,2,batch_first=True)
    model=SimpleNamespace(GRU_model=SimpleNamespace(rnn=net),device='cpu')
    batch=(torch.randn(800,20,21),None)
    z=torch.arange(800*20*64,dtype=torch.int64)
    u=(((z*1543+z//47*617+31)%2047-1023).float()*2**-15).reshape(800,20,64)
    witness={'batch':digest(batch[0][:,:,:-1].float()),'dY':digest(u)}
    returned=[]
    def compute(s,g):
        out=l1_dw(s,g,convert=True);returned.append(out);return out
    def linked(x,*w):
        if w[0].shape[1]==20:return baseline(x,*w)
        return run_layer(x,*w,baseline=baseline,compute=compute)
    with patch.object(torch.ops.aten,'_thnn_fused_gru_cell',cell):
        result=env['sequence'](model,batch,linked,witness)
    a,b=result['d.weight_ih_l1'],result['d.weight_hh_l1']
    assert not torch.equal(a,b)
    assert a.untyped_storage().data_ptr()!=b.untyped_storage().data_ptr()
    for v in (a,b):assert sum(torch.equal(v,r) for r in returned)==1
    # Reproduce the exact observed signature by an intentionally faulty reused buffer.
    buffer=torch.empty(192,64)
    calls=[]
    def bad_compute(s,g):
        buffer.copy_(l1_dw(s,g,convert=True));calls.append(digest(buffer));return buffer
    def bad_linked(x,*w):
        if w[0].shape[1]==20:return baseline(x,*w)
        return run_layer(x,*w,baseline=baseline,compute=bad_compute)
    with patch.object(torch.ops.aten,'_thnn_fused_gru_cell',cell):
        bad=env['sequence'](model,batch,bad_linked,witness)
    duplicate=torch.equal(bad['d.weight_ih_l1'],bad['d.weight_hh_l1'])
    assert duplicate and calls[0]!=calls[1]
    net.zero_grad(set_to_none=True)
    intended={}
    def bad_training_compute(s,g):
        value=l1_dw(s,g,convert=True)
        role='recurrent' if not bool(s[:800].abs().sum()) else 'input'
        intended[role]=value.detach().clone()
        buffer.copy_(value);return buffer
    lo=baseline(batch[0][:,:,:-1].float(),net.weight_ih_l0,net.weight_hh_l0,net.bias_ih_l0,net.bias_hh_l0)
    with patch.object(torch.ops.aten,'_thnn_fused_gru_cell',cell):
        hi=run_layer(lo,net.weight_ih_l1,net.weight_hh_l1,net.bias_ih_l1,net.bias_hh_l1,baseline=baseline,compute=bad_training_compute)
        hi.square().mean().backward()
    backward_correct=(torch.equal(net.weight_ih_l1.grad,intended['input']) and
                      torch.equal(net.weight_hh_l1.grad,intended['recurrent']))
    assert backward_correct and not torch.equal(net.weight_ih_l1.grad,net.weight_hh_l1.grad)
    # Hypothesis discriminator, not proof that the real backend reuses this way.
    print(json.dumps({'shared_buffer_injected_archived_vjp_duplicate':duplicate,'shared_buffer_injected_backward_still_correct':backward_correct,'not_actual_device_root_cause':True,'cpu_only':True,'torch':torch.__version__,'cases_A_to_E':orders,'retained_first_result_checked':True,
       'fault_injections':detected,'archived_collector_distinct':True,'input_sha':digest(a),'recurrent_sha':digest(b),
       'input_first4':a.flatten()[[0,4096,8192,12287]].tolist(),'recurrent_first4':b.flatten()[[0,4096,8192,12287]].tolist()},indent=2))


if __name__=='__main__':main()
