from pathlib import Path
exec(Path('probe.py').read_text().split('with torch.no_grad():\n    run')[0].replace('ds=init_instance_by_config', "m=init_instance_by_config(cfg['task']['model']);ds=init_instance_by_config"))
import hashlib,copy
import qlib.contrib.model.npu_rnn as module
torch.npu.matmul.allow_hf32=False
model=m.GRU_model
class Done(Exception): pass
def check(loader):
    data,w=next(iter(loader)); train=data[:,:,:-1].float().contiguous();y=data[:,-1,-1]
    assert hashlib.sha256(train.numpy().tobytes()).hexdigest()=='598add0a9585efc275e1d91849d03e230901233908277e61c0550b09897809a5'
    cpu=copy.deepcopy(model).cpu().double()
    def ref(z):return cpu.fc_out(cpu.rnn(z.double())[0][:,-1]).flatten()
    with torch.no_grad():
        pre=ref(x); pairs=[]
        for i in range(0,len(x),32):
            ix=pre[i:i+32].argsort()+i;g=pre[ix].diff(); j=(g>0).nonzero().flatten();j=j[g[j].argsort()]
            pairs.extend([(int(ix[t]),int(ix[t+1])) for t in (j[0],j[len(j)//2])])
    m.loss_fn(ref(train),y.double(),w.double()).backward()
    torch.nn.utils.clip_grad_value_(cpu.parameters(),3)
    torch.optim.Adam(cpu.parameters(),lr=m.lr).step()
    with torch.no_grad():target=ref(x)
    rms=lambda t:t.square().mean().sqrt().item()
    for form in ('A','L'):
        module.gru_layer_forward=fns[form];net=copy.deepcopy(model);opt=torch.optim.Adam(net.parameters(),lr=m.lr)
        loss=m.loss_fn(net(train.npu()),y.npu(),w.npu());loss.backward();torch.nn.utils.clip_grad_value_(net.parameters(),3);opt.step()
        with torch.no_grad():
            gerr=torch.cat([(p.grad.cpu().double()-r.grad).flatten() for p,r in zip(net.parameters(),cpu.parameters())])
            perr=torch.cat([(p.cpu().double()-r).flatten() for p,r in zip(net.parameters(),cpu.parameters())])
            e=net(x.npu()).flatten().cpu().double()-target;a,b=zip(*pairs);pair=e[list(a)]-e[list(b)]
            print('UPDATE',form,rms(gerr),rms(perr),rms(e),rms(pair[::2]),rms(pair[1::2]),flush=True)
    raise Done
m.train_epoch=check
try:m.fit(ds)
except Done:pass
