import hashlib,io,json,pickle,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sha=lambda b:hashlib.sha256(b).hexdigest()
base=Path.cwd().parent
source=(base/'fp64/replay.py').read_text()
exec(source[source.index('def business'):source.index('cfg=YAML')])
exec(source[source.index('class CPUReader'):source.index('torch.set_num_threads')])
def signature(run):
    row=json.loads((run/'result.json').read_text())
    art,=run.glob('mlruns/*/'+row['id']+'/artifacts')
    with (art/'params.pkl').open('rb') as f: model=CPUReader(f).load()
    state=model.ALSTM_model.state_dict()
    params=sha(json.dumps({k:[str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())] for k,t in sorted(state.items())},sort_keys=True).encode())
    pred=pd.read_pickle(art/'pred.pkl').iloc[:,0];ric=pd.read_pickle(art/'sig_analysis/ric.pkl')
    assert len(pred)==261207 and len(ric)==871 and pred.index.is_unique and ric.index.is_unique
    def series(s):
        return sha(str(s.dtype).encode()+pd.util.hash_pandas_object(s.sort_index(),index=True).values.astype('<u8').tobytes())
    pf=art/'portfolio_analysis';biz=business(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl'))
    opt=getattr(model,'train_optimizer',None);res=[v['residual'] for v in opt.state.values() if 'residual' in v] if opt is not None else []
    return dict(id=row['id'],parameters_buffers=params,prediction=series(pred),daily_ric=series(ric),rank_sd=float(ric.std()),business=biz,residual_tensors=len(res),nonzero_residual_tensors=sum(int(torch.any(t!=0)) for t in res))
print('SIGNATURES',json.dumps([signature(base/'run01'),signature(Path('run01'))]))
