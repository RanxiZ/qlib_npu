import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path('/workspace/gru_alignment')
def recorder(folder,run):
    a,=(root/folder).glob(f'mlruns/*/{run}/artifacts/portfolio_analysis')
    return tuple(pd.read_pickle(a/f) for f in ('report_normal_1day.pkl','positions_normal_1day.pkl','indicators_normal_1day_obj.pkl'))
arms={'A':recorder('joint_formal_w37tGr','11c5b697a0654e8e8d0dd86b8faada27'),
      'B':pd.read_pickle(root/'gspec_mixed_DZdPGz/business.pkl'),
      'C':pd.read_pickle(root/'gspec04_c_6d50014f/business.pkl'),
      'D':recorder('mixed_formal_cebSDd','6d50014fe0b54733ba199def1126b8f5')}
def date(d):return d.strftime('%Y-%m-%d')
def holdings(p):return {k:float(p.get_stock_amount(k)) for k in p.get_stock_list()}
def calls(obj,keys):
    return {d:pd.DataFrame({k:pd.Series(np.asarray(row.data[k].data),index=row.data[k].index.tolist()) for k in keys}).sort_index()
            for d,row in obj.order_indicator_his.items()}
def view(r):
    excess=r['return']-r['bench']
    return pd.DataFrame({'gross':excess,'net':excess-r['cost'],'cost':r['cost']})
days=arms['A'][0].index
assert len(days)==871 and days.is_unique and days.is_monotonic_increasing
for report,pos,_ in arms.values():assert report.index.equals(days) and set(pos)==set(days)
results={'calendar':hashlib.sha256('\n'.join(map(date,days)).encode()).hexdigest(),'arms':{},'pairs':{}}
for name,(report,_,_) in arms.items():
    v=view(report)
    results['arms'][name]={'annual_factor':238,'mean':v.mean().to_dict(),'std':v.std(ddof=1).to_dict(),'quarter':v.groupby(days.to_period('Q').astype(str)).sum().to_dict(orient='index')}
for a,b in ('AB','CD','AC','BD'):
    ar,ap,ai=arms[a];br,bp,bi=arms[b];av,bv=view(ar),view(br);delta=bv-av
    assert ar['bench'].equals(br['bench'])
    path={'members':[],'quantities':[],'orders':[],'fills':[]}
    for d in days:
        ah,bh=holdings(ap[d]),holdings(bp[d])
        if set(ah)!=set(bh):path['members'].append(d)
        if ah!=bh:path['quantities'].append(d)
    for label,keys in [('orders',['amount','trade_dir']),('fills',['deal_amount','trade_dir','trade_price'])]:
        aa,bb=calls(ai,keys),calls(bi,keys)
        path[label]=[d for d in sorted(aa.keys()|bb.keys()) if d not in aa or d not in bb or not aa[d].equals(bb[d])]
    top=delta['gross'].abs().nlargest(5).index
    witness=[]
    for d in dict.fromkeys([*path['fills'][:1], *[p for t in top for p in [next((z for z in reversed(path['fills']) if z<t),None)] if p is not None]]):
        prior=days[days<d]
        ad,bd=aa.get(d),bb.get(d)
        def filled(frame):
            if frame is None:return {}
            return {str(k):int(v.trade_dir) for k,v in frame.iterrows() if v.deal_amount>0}
        af,bf=filled(ad),filled(bd)
        witness.append(dict(day=date(d),prior=date(prior[-1]) if len(prior) else None,
                            only_left={k:v for k,v in af.items() if k not in bf},
                            only_right={k:v for k,v in bf.items() if k not in af}))
    results['pairs'][a+b]={'fill_witness':witness,'path':{k:[len(ds),date(ds[0]) if ds else None] for k,ds in path.items()},
        'sum':delta.sum().to_dict(),'mean':delta.mean().to_dict(),'std_delta':(bv.std()-av.std()).to_dict(),'daily_delta_std':delta.std().to_dict(),
        'top':[dict(day=date(d),**delta.loc[d].to_dict(),members_differ=d in path['members'],
                    prior_fill_difference=next((date(p) for p in reversed(path['fills']) if p<d),None)) for d in top],
        'largest_abs_cumulative':{k:[date(v.abs().idxmax()),float(v.loc[v.abs().idxmax()])] for k,v in delta.cumsum().items()}}
print(json.dumps(results,allow_nan=False))
