import hashlib,json,math,struct,time
from pathlib import Path
MID=(1.,1.+2**-11-2**-23,1.+2**-11,1.+2**-11+2**-23,1.+2**-10)
PERSIST=("RNN_blockPersist_fp_GRU","persistRNN_addBias","RNN_blockPersist_bp_GRU_FMA")
TIME_CASES=(((0,1.),(6,2**-25),(19,-1.)),((0,1.),(6,-1.),(19,2**-25)),((0,2**-25),(6,1.),(19,-1.)),((2,1.),(9,2**-25),(17,-1.)))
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
    (work/(name+".dispatch.json")).write_text(json.dumps(dict(ops=ops,kernels=kernels,associated=sorted({k.name for e in events if e.name in ("aten::_cudnn_rnn","aten::_cudnn_rnn_backward") for k in e.kernels}))))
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

def control(work):
    import torch
    model=torch.nn.GRU(64,64,num_layers=2,batch_first=True,device="cuda").train()
    x=torch.zeros(800,20,64,device="cuda").requires_grad_()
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
