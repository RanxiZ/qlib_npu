(
set -eu
echo ALSTM_PRODUCTION_WITNESS_BEGIN
trap 'echo "ALSTM_PRODUCTION_WITNESS_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"; test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader)"
cd "$(mktemp -d /tmp/alstm_production.XXXXXX)"; echo "LOCAL $PWD"
/usr/bin/python -u - >witness.log 2>&1 <<'PYW' || { status=$?; tail -12 witness.log; exit "$status"; }
import ast,hashlib,json;from pathlib import Path
src=ast.parse(Path('/tmp/alstm_mspec02.VFKHuR/diagnosis.py').read_text());stop=next(i for i,n in enumerate(src.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='j' and '260800' in ast.unparse(n.iter))
exec(compile(ast.Module(src.body[:stop],[]),'frozen_setup','exec'));assert hashlib.sha256(Path(__import__('inspect').getfile(type(net))).read_bytes()).hexdigest()=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362' and fp=='b584dc693d233f1832fe420e0d2f112988629f89d2aefeaf6f79a66e045adf4a' and g.forward.__func__ is torch.nn.GRU.forward and torch.__version__=='2.10.0a0+b4e4ee81d3.nv25.12' and torch.backends.cudnn.version()==91700
from torch.nn import functional as F
tensor_sha=lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def build_common(raw,cls):
    assert raw.device.type=='cpu' and raw.dtype==torch.float32 and tuple(raw.shape)==(800,20,20);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False;torch.manual_seed(20261123)
    n=cls(d_feat=20,hidden_size=64,num_layers=2,dropout=0.,rnn_type='GRU').eval()
    parts={k:{a:[str(b.dtype),list(b.shape),tensor_sha(b)] for a,b in seq} for k,seq in [('parameters',n.named_parameters()),('buffers',n.named_buffers())]};assert hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
    n=n.double()
    with torch.no_grad():
        h=n.rnn(n.net(raw.double()))[0].float().contiguous();s=n.att_net[:-1](h.double()).float().contiguous();p=s.double().softmax(1).float().contiguous()
        weighted=(h*p).double().sum(1);z=torch.cat((h[:,-1],weighted.float()),1).contiguous();w=n.fc_out.weight.float().contiguous();b=n.fc_out.bias.float().contiguous();aw=n.att_net.att_fc_in.weight.float().contiguous();ab=n.att_net.att_fc_in.bias.float().contiguous();av=n.att_net.att_fc_out.weight.float().contiguous()
        refs={'softmax':s.double().softmax(1),'weighted':weighted,'readout':F.linear(z.double(),w.double(),b.double()),'attention_projection':F.linear(h.double(),aw.double(),ab.double()),'attention_logits':n.att_net[:-1](h.double())}
    return {'raw':raw,'H':h,'S':s,'P':p,'Z':z,'W':w,'b':b,'AW':aw,'Ab':ab,'Av':av},refs
def pack(value,ref):
    z=value.detach().cpu().double();d=z-ref;scale=float(ref.square().mean().sqrt());ids=torch.linspace(0,z.numel()-1,32,dtype=torch.int64);rms=float(d.square().mean().sqrt());return dict(rms=rms,max_abs=float(d.abs().max()),relative_rms=rms/scale if scale else None,abs_quantiles=torch.quantile(d.abs().flatten(),torch.tensor([.5,.95,.99],dtype=torch.float64)).tolist(),reference_sha=tensor_sha(ref),coords=z.flatten()[ids].tolist(),sha=tensor_sha(z.float()))
taps={};handles=[]
for name,module in [('H',net.att_net),('S',net.att_net.att_softmax),('Z',net.fc_out)]:handles.append(module.register_forward_pre_hook(lambda m,a,k=name:taps.update({k:a[0].detach().clone()})))
handles.append(net.att_net.att_softmax.register_forward_hook(lambda m,a,z:taps.update({'P':z.detach().clone()})))
with torch.no_grad():
    for j in (0,260800):
        taps.clear();original=batch(j);assert np.array_equal(original,A.iloc[j:j+800].values)
        h,s,p0,z=[taps[k] for k in ('H','S','P','Z')];assert tuple(h.shape[1:])==(20,64) and all(t.is_cuda and t.dtype==torch.float32 for t in (h,s,p0,z))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as pr:
            att=net.att_net(h);sm=s.softmax(1);product=h*p0;weighted=product.sum(1);head=net.fc_out(z);mv=torch.addmv(net.fc_out.bias.expand(len(z)),z,net.fc_out.weight[0]).unsqueeze(1);torch.cuda.synchronize()
        assert torch.equal(att,p0) and torch.equal(sm,p0) and torch.equal(weighted,z[:,64:]) and np.array_equal(head.flatten().cpu().numpy(),original)
        pr.export_chrome_trace(f'operators_{j}.json')
        print('ACTUAL',j,json.dumps(dict(shapes={k:list(t.shape) for k,t in [('H',h),('S',s),('P',p0),('product',product),('Z',z)]},strides={k:list(t.stride()) for k,t in [('H',h),('S',s),('P',p0),('product',product),('Z',z)]},head_addmv_equal=torch.equal(head,mv),head_addmv_max=float((head-mv).abs().max()),path=[(e.name,e.input_shapes,[k.name for k in e.kernels]) for e in pr.events() if e.kernels and e.name in ('aten::addmm','aten::mm','aten::bmm','aten::_softmax','aten::mul','aten::sum','aten::tanh','aten::add','aten::add_','aten::addmv')])))
        if j==0:layouts={k:t.stride() for k,t in [('H',h),('S',s),('P',p0),('Z',z)]}
    for handle in handles:handle.remove()
    raw=torch.from_numpy(np.ascontiguousarray(v[np.arange(800)]))[:,:,:-1].float().contiguous();shared,refs=build_common(raw,type(net))
    cuda={k:torch.empty_strided(t.shape,layouts[k],device='cuda',dtype=torch.float32).copy_(t) if k in layouts else t.cuda() for k,t in shared.items() if k!='raw'};[cuda[k].requires_grad_(True) for k in ('W','b','AW','Ab','Av')]
    projection=F.linear(cuda['H'],cuda['AW'],cuda['Ab']);outputs={'attention_projection':projection,'attention_logits':F.linear(projection.tanh(),cuda['Av']),'softmax':cuda['S'].softmax(1),'weighted':(cuda['H']*cuda['P']).sum(1),'readout':torch.nn.functional.linear(cuda['Z'],cuda['W'],cuda['b'])}
    print('COMMON_IDENTITY',json.dumps({k:tensor_sha(t) for k,t in shared.items()}))
    for name,t in outputs.items():print('COMMON_ARM',name,json.dumps(pack(t,refs[name])))
    assert fingerprint()==fp and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    print('PASS limited_production_operators_no_training_no_backtest')
PYW
grep -E '^(MSPEC IDENTITY|ACTUAL|COMMON_|PASS)' witness.log
)
