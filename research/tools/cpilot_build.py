"""Build a single-run driver using the verified B workflow, with isolated artifacts."""
from pathlib import Path
import sys
base,out=map(Path,sys.argv[1:]);s=base.read_text()
hook="""    original_step=torch.optim.Adam.step
    original_init=mod.ALSTM.__init__
    owned=[]
    def init(model,*args,**kwargs):
        original_init(model,*args,**kwargs); opt=model.train_optimizer; group,=opt.param_groups
        assert not owned and not opt.state and (group['lr'],group['betas'],group['eps'],group['weight_decay'])==(.001,(.9,.999),1e-8,0)
        def digest(t):return [str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())]
        net=model.ALSTM_model;parts={k:{n:digest(t) for n,t in items} for k,items in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
        assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
        owned.append(opt)
    @torch.no_grad()
    def step(opt,*a,**kw):
        if not owned or opt is not owned[0]:return original_step(opt,*a,**kw)
        assert not a and not kw
        ps=opt.param_groups[0]['params'];old=torch._foreach_add(ps,0.);torch._foreach_zero_(ps);original_step(opt)
        for p in ps:
            if 'residual' not in opt.state[p]:opt.state[p]['residual']=torch.zeros_like(p)
        e=[opt.state[p]['residual'] for p in ps];y=torch._foreach_sub(ps,e);new=torch._foreach_add(old,y)
        torch._foreach_copy_(e,torch._foreach_sub(torch._foreach_sub(new,old),y));torch._foreach_copy_(ps,new)
    mod.ALSTM.__init__=init;torch.optim.Adam.step=step
"""
s=s.replace("    cli.workflow(",hook+"    cli.workflow(").replace("root=Path('/tmp/alstm_B_five_20261125' if gpu else '/workspace/alstm_B_five_20261125')","root=Path(__file__).resolve().parent")
s=s[:s.index('    for i,r in enumerate(rows):')] + "    print('RESULT',json.dumps(rows[0]),flush=True)\n"+s[s.index("if __name__=='__main__':"):]
s=s.replace('while sum(map(valid,rows))<5:',"if not rows:\n        assert not list(root.glob('run[0-9]*')), 'Existing unsettled run: inspect before any retry'")
s=s.replace("        if gpu and errors:\n            raise RuntimeError(f'{d}: GPU monitor errors recorded; inspect PID visibility before retrying')","")
s=s.replace("'monitor_errors':", "'monitor_errors':")
s=s.replace("        (d/'result.json').write_text", """        art=folder.parent/'artifacts';ric=pd.read_pickle(art/'sig_analysis/ric.pkl').sort_index()
        assert len(ric)==871 and ric.index.is_unique and abs(ric.mean()-float(vals['Rank IC']))<1e-12
        r.update(rank_sd=float(ric.std()),monitor_errors=list(dict.fromkeys(errors)),driver_sha=sha(Path(__file__).read_bytes()),days=len(ric))
        (d/'result.json').write_text""")
out.write_text(s);compile(s,str(out),'exec')
