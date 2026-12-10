"""Per-day invariant signatures for comparing local recorder artifacts."""
import hashlib,json,sys
import pandas as pd
from pathlib import Path
def signatures(art):
    pred=pd.read_pickle(art/'pred.pkl').iloc[:,0]; port=art/'portfolio_analysis'
    pos=pd.read_pickle(port/'positions_normal_1day.pkl'); obj=pd.read_pickle(port/'indicators_normal_1day_obj.pkl')
    sha=lambda x:hashlib.sha256(json.dumps(x,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    out={}
    for day,ss in pred.groupby(level='datetime'):
        rr=ss.droplevel('datetime').rank().sort_index()
        day=pd.Timestamp(day); vals=obj.order_indicator_his[day].data
        def fields(names):
            parts={}
            for name in names:
                s=vals[name];parts[name]=sorted(zip(map(str,s.index.tolist()),map(float.hex,map(float,s.data))))
            return sha(parts)
        out[str(day.date())]=dict(rank=sha(list(zip(map(str,rr.index),rr.tolist()))),holdings=sha(sorted(pos[day].get_stock_list())),orders=fields(['amount','trade_dir']),fills=fields(['deal_amount','trade_dir','trade_price']))
    return out
if __name__=='__main__':print(json.dumps(signatures(Path(sys.argv[1]))))
