# Uses the frozen panel setup in probe.py without launching its expression comparison.
from pathlib import Path
exec(Path('probe.py').read_text().split('with torch.no_grad():\n    run')[0])
torch.npu.matmul.allow_hf32=False
def cpu(a): return a.detach().cpu().double()
def gates(i,g):
    ir,iz,inn=i.chunk(3,-1);gr,gz,gn=g.chunk(3,-1)
    return (iz+gz).sigmoid(),(inn+(ir+gr).sigmoid()*gn).tanh()
def mix(z,n,h):return (1-z)*n+z*h
def rms(a):return a.square().mean().sqrt().item()
with torch.no_grad():
 for step in (0,2456):
    w=torch.load(root/f'p2_order_retry_N5hi2R/before_{step}.pt',map_location='cpu',weights_only=True)
    u=x.to('npu'); exact=x.double()
    for layer in range(2):
        wi,wh,bi,bh=[w[f'rnn.{k}_l{layer}'][0].double() for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        i=F.linear(u,wi.float().npu(),bi.float().npu()); ic=cpu(i)
        frozen=F.linear(cpu(u),wi,bi); full=F.linear(exact,wi,bi)
        h=u.new_zeros(len(x),64); prev=cpu(h); hist=[]; truth=[]; rows=[]
        for t in range(20):
            h0=cpu(h);g=F.linear(h,wh.float().npu(),bh.float().npu());z,n=gates(i[:,t],g)
            h=mix(z,n,h);hist.append(h)
            def calc(ip,hp,gp):return mix(*gates(ip,gp),hp)
            gh=F.linear(h0,wh,bh)
            ref=calc(full[:,t],prev,F.linear(prev,wh,bh))
            path=[ref,calc(frozen[:,t],prev,F.linear(prev,wh,bh)),calc(frozen[:,t],h0,gh),calc(ic[:,t],h0,gh),calc(ic[:,t],h0,cpu(g)),mix(cpu(z),cpu(n),h0),cpu(h)]
            terms=[y-a for a,y in zip(path,path[1:])]
            assert (sum(terms)-(path[-1]-ref)).abs().max()<1e-14
            rows.append([rms(e) for e in terms]+[rms(path[-1]-ref)]);prev=ref;truth.append(ref)
        u=torch.stack(hist,1);exact=torch.stack(truth,1)
        print('PART',json.dumps(dict(step=step,layer=layer,terms=['lower_input','previous_state','input_projection','hidden_projection','gates','mix','total'],rms=rows)),flush=True)
