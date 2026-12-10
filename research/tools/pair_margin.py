from pathlib import Path
exec(compile(Path(__file__).with_name('head.py').read_text().split("for state in ('initial','best'):")[0],'setup','exec'))
import pandas as pd
v=ds.prepare('test',col_set=['feature','label'],data_key='infer');v.config(fillna_type='ffill+bfill');idx=v.get_index()
C=pd.read_pickle(ck.parent/'pred.pkl').iloc[:,0].reindex(idx);D=pd.read_pickle('/workspace/alstm_B_five_20261125/pred64.pkl').iloc[:,0].reindex(idx)
changed=np.flatnonzero((C.groupby(level='datetime').rank()!=D.groupby(level='datetime').rank()).values);assert len(changed)==8
net.load_state_dict(trained);net.eval();ref=copy.deepcopy(net).cpu().double();rows=[]
with torch.no_grad():
    for chunk in np.unique(changed//m.pred_batch_size):
        start=int(chunk*m.pred_batch_size); ids=np.arange(start,min(start+m.pred_batch_size,len(v)));loc=changed[changed//m.pred_batch_size==chunk]-start
        x=torch.tensor(v[ids][:,:,:-1].copy()).float();h=rr(net.rnn,net.net(x.to(dev)));a=net.att_net(h);ws=(h*a).sum(1)
        out=net.fc_out(torch.cat([h[:,-1],ws],1)).flatten().cpu()[loc];assert np.array_equal(out.numpy(),C.iloc[ids[loc]].values)
        H=cpu(h[loc]);A=cpu(a[loc]);R=ref.rnn(ref.net(x[loc].double()))[0];ra=ref.att_net(R);fa=ref.att_net(H);az=cpu(net.att_net[:-1](h)[loc]).softmax(1);w=ref.fc_out.weight.flatten();v64=ref(x[loc].double());assert (v64-torch.tensor(D.iloc[ids[loc]].values)).abs().max()<1e-14
        comp=dict(last=(H[:,-1]-R[:,-1])@w[:64],sequence=((H*fa-R*ra).sum(1))@w[64:],score=((H*(az-fa)).sum(1))@w[64:],softmax=((H*(A-az)).sum(1))@w[64:],weighted=(cpu(ws[loc])-(H*A).sum(1))@w[64:])
        comp['linear']=cpu(out)-(torch.cat([H[:,-1],cpu(ws[loc])],1)@w+ref.fc_out.bias)
        for j,k in enumerate(ids[loc]):rows.append(dict(day=str(idx[k][0]),stock=idx[k][1],C=float(out[j]),D=float(v64[j]),terms={n:float(t[j]) for n,t in comp.items()}))
print('PAIRS',json.dumps(rows))
