import hashlib, inspect, json, math, struct, sys, time
from pathlib import Path

CONFIG = Path("/tmp/gru_a100_five_135o7yej/seeded.yaml")
A0 = "b4d9ae54eb4143b99a5f6449f3f05260"
BATCH = "598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5"
INIT = "b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a"
DY = "6d578f2f715e2093350f0813132b6b433ce44b186dcaadd72056b26675b7dcb6"
PARAMS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
MID = (1.0, 1.0+2**-11-2**-23, 1.0+2**-11, 1.0+2**-11+2**-23, 1.0+2**-10)
PERSIST = ("RNN_blockPersist_fp_GRU", "persistRNN_addBias", "RNN_blockPersist_bp_GRU_FMA")
TIME_CASES = (
    ((0,1.0),(6,2**-25),(19,-1.0)),
    ((0,1.0),(6,-1.0),(19,2**-25)),
    ((0,2**-25),(6,1.0),(19,-1.0)),
    ((2,1.0),(9,2**-25),(17,-1.0)),
)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def cpu(t):
    return t.detach().cpu().contiguous()

def ts(t):
    return sha(cpu(t).numpy().tobytes())

def report(kind, **info):
    print("RESULT", kind, json.dumps(info, allow_nan=False, separators=(",", ":")), flush=True)

def fpword(v):
    return struct.unpack("<I",struct.pack("<f",v))[0]

def f32(v):
    return struct.unpack("<f",struct.pack("<f",v))[0]

def round_tf(v, mode):
    bits = fpword(v)
    inc = 4095+((bits>>13)&1) if mode=="rne" else 4096
    return struct.unpack("<f",struct.pack("<I",(bits+inc)&~8191))[0]

def time_f32(values):
    s = 0.0
    for v in values:
        s = f32(s+v)
    return s

def control_cases():
    rows=[]
    signed = [v for s in (1,-1) for v in [s*x for x in MID]]
    for i,v in enumerate(signed):
        rows.append((i, v, ((0,1.0),), "H"))
        rows.append((i+10, 1.0, ((0,4*v),), "G"))
    for i, contributions in enumerate(TIME_CASES,20):
        rows.append((i, 1.0, tuple((t, 4*p*2**t) for t,p in contributions), "time"))
    return sorted(rows)

def measurement(a,b):
    d=(b.double()-a.double()).abs().flatten()
    n=d.numel()
    return dict(rms=float(d.square().mean().sqrt()),mae=float(d.mean()),
                p99=float(d.kthvalue((99*n+99)//100).values),max_abs=float(d.max()),
                unequal=int(a.ne(b).sum()),shape=list(a.shape))

def native_call(name, model, params, forward, x, h0, u, work):
    from torch.profiler import profile, ProfilerActivity, record_function
    import torch
    started=time.monotonic()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
        with record_function(name+"_forward"):
            y, hn, l0 = forward(model,x,h0)
        with record_function(name+"_backward"):
            grad=torch.autograd.grad(y, (x,h0,*params.values()), u)
        torch.cuda.synchronize()
    elapsed=time.monotonic()-started
    events=prof.events()
    ops=sorted(e.name for e in events if e.name in ("aten::_cudnn_rnn","aten::_cudnn_rnn_backward"))
    kernels=sorted({e.name for e in events if str(e.device_type).endswith(".CUDA")
                    and any(k in e.name.lower() for k in ("persist","tensorop","sgemm","splitk","gru"))})
    expected=2 if name=="split" else 1
    assert ops.count("aten::_cudnn_rnn")==ops.count("aten::_cudnn_rnn_backward")==expected
    prof.export_chrome_trace(str(work/f"{name}.trace.json"))
    report("dispatch",arm=name,ops=ops,kernels=kernels,
           persistent_anchors=all(any(k in s for s in kernels) for k in PERSIST),
           profiled_seconds=elapsed,y_stride=list(y.stride()),x_stride=list(x.stride()))
    out={"sequence":y,"final":hn,"dX":grad[0],"dH0":grad[1],
         **{f"d.{k}":g for k,g in zip(params,grad[2:])}}
    if l0 is not None: out["layer0"]=l0
    out={k:cpu(v) for k,v in out.items()}
    assert all(bool(t.isfinite().all()) for t in out.values())
    return out

def native(model,x,h0):
    y,hn=model(x,h0)
    return y,hn,None

def split(model,x,h0):
    import torch
    from torch.profiler import record_function
    with record_function("split_l0"):
        lo,hn0=model[0](x,h0[:1])
    with record_function("split_l1"):
        hi,hn1=model[1](lo,h0[1:])
    return hi,torch.cat((hn0,hn1)),lo

def real_case(net,x,h0,u,work,expected):
    import torch
    real=net.rnn
    params=dict(real.named_parameters())
    a=native_call("native",real,params,native,x,h0,u,work)
    assert a.keys()==expected.keys()
    report("archive_anchor", matches={k:ts(t)==expected[k] for k,t in a.items()})
    blocks=[torch.nn.GRU(width,64,batch_first=True,device="cuda").train() for width in (20,64)]
    split_params={}
    with torch.no_grad():
        for i,m in enumerate(blocks):
            for key in PARAMS:
                src=params[f"{key}_l{i}"]
                dest=getattr(m,f"{key}_l0")
                dest.copy_(src)
                split_params[f"{key}_l{i}"]=dest
            m.flatten_parameters()
    s=native_call("split",blocks,split_params,split,x,h0,u,work)
    for k,t in a.items():
        other=s[k]
        idx=[0,t.numel()//3,2*t.numel()//3,t.numel()-1]
        report("real_pair",tensor=k,stats=measurement(t,other),native_sha=ts(t),split_sha=ts(other),
               indices=idx,native_values=t.flatten()[idx].tolist(),split_values=other.flatten()[idx].tolist())
    report("split_l0_scope",sha=ts(s["layer0"]),shape=list(s["layer0"].shape),
           native_l0_directly_observed=False)
    torch.save({"native":a,"split":s},work/"real_pair.pt")

def control(work):
    import torch
    model=torch.nn.GRU(20,64,num_layers=2,batch_first=True,device="cuda").train()
    x=torch.zeros(800,20,20,device="cuda").requires_grad_()
    h=torch.zeros(2,800,64)
    u=torch.zeros(800,20,64)
    rows=control_cases()
    with torch.no_grad():
        for param in model.parameters(): param.zero_()
        model.flatten_parameters()
    for i,carrier,values,_ in rows:
        h[0,i,1],h[1,i,1]=2*carrier,carrier
        for t,v in values:
            u[i,t,i]+=v
            if t: u[i,t-1,i]-=v/2
    # Independently replay hidden adjoints. Supports one selected use or isolated time sums.
    for i,_,values,_ in rows:
        want=dict(values)
        adjoint=0.
        for t in reversed(range(20)):
            adjoint=f32(float(u[i,t,i])+.5*adjoint)
            assert adjoint==want.get(t,0.)
    result=native_call("controlled",model,dict(model.named_parameters()),native,
                       x,h.cuda().requires_grad_(),u.cuda(),work)
    y=result["sequence"]
    carriers=h[1,:,1,None]*torch.tensor([2**(-1-t) for t in range(20)])
    carrier_valid = torch.equal(y[:,:,1],carriers)
    first_final_expected = h[0,:,1] * 2**-20
    l0_final_valid = torch.equal(result["final"][0,:,1], first_final_expected)
    witness=[]
    for i,c,values,kind in rows:
        terms=[math.ldexp(c,-t)*v*.25 for t,v in values]
        row={ "coordinate":[128+i,1], "kind":kind, "terms_hh":terms,
              "observed_hh":float(result["d.weight_hh_l1"][128+i,1]),
              "observed_ih":float(result["d.weight_ih_l1"][128+i,1]),
              "observed_db_hh":float(result["d.bias_hh_l1"][128+i]),
              "observed_db_ih":float(result["d.bias_ih_l1"][128+i]),
              "exact_hh":math.fsum(terms), "exact_ih":2*math.fsum(terms),
              "chronological_hh":time_f32(terms),"reverse_hh":time_f32(reversed(terms))}
        if kind!="time":
            g=values[0][1]*.25
            row["oracle_hh"]={m:[f32(round_tf(c,m)*g),f32(c*round_tf(g,m))] for m in ("rne","rna")}
            row["exact_db_hh"],row["exact_db_ih"]=g,2*g
        witness.append(row)
    report("controlled_dw",rows=witness,carrier_valid=carrier_valid,l0_final_valid=l0_final_valid)
    torch.save(result,work/"controlled.pt")

def main():
    import qlib
    import torch
    from qlib.utils import init_instance_by_config
    from ruamel.yaml import YAML
    work=Path(sys.argv[1])
    expected=json.loads(Path(sys.argv[2]).read_text())
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()=="NVIDIA A100-SXM4-80GB"
    assert torch.__version__=="2.10.0a0+b4e4ee81d3.nv25.12" and torch.version.cuda=="13.1"
    assert torch.backends.cudnn.version()==91700 and torch.get_float32_matmul_precision()=="high"
    assert torch.backends.cudnn.enabled and torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert sha(CONFIG.read_bytes())=="f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375"
    config=YAML(typ="safe").load(CONFIG)
    assert config["task"]["model"]["kwargs"]["seed"]==20261123
    qlib.init(**config["qlib_init"])
    m,ds=(init_instance_by_config(config["task"][k]) for k in ("model","dataset"))
    assert sha(Path(inspect.getfile(type(m))).read_bytes())=="d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c"
    net=m.GRU_model
    def state():
        return sha(b"".join(k.encode()+bytes(1)+cpu(v).numpy().tobytes() for k,v in net.state_dict().items()))
    assert state()==INIT and m.batch_size==800 and not m.train_optimizer.state
    class Complete(Exception): pass
    def first(loader):
        net.train()
        data,w=next(iter(loader))
        x=data[:,:,:-1].to(m.device).float().requires_grad_()
        assert ts(x)==BATCH and ts(data[:,-1,-1])==expected["label"] and ts(w)==expected["sample_weight"]
        torch.set_num_threads(1)
        assert tuple(x.shape)==(800,20,20) and net.rnn.dropout==0
        h=x.new_zeros(2,800,64).requires_grad_()
        j=torch.arange(800*20*64,dtype=torch.int64)
        u=((((j*1543+j//47*617+31)%2047)-1023).float()*2**-15).reshape(800,20,64).cuda()
        assert ts(u)==DY
        report("identity",reference=A0,seed=20261123,batch=ts(x),state=state(),h0=ts(h),dY=ts(u))
        real_case(net,x,h,u,work,expected["tensors"])
        control(work)
        assert state()==INIT and not m.train_optimizer.state
        report("complete",updates=0,real_arms=2,controlled_arms=1)
        raise Complete
    m.train_epoch=first
    try:
        m.fit(ds,save_path=str(work/"unused.pt"))
    except Complete:
        return
    raise RuntimeError("The real loader was not observed")

if __name__=="__main__":
    main()
