import json,sys
from pathlib import Path
import pandas as pd
base=Path('/workspace/gru_alignment')
cfg=[('C','2018-01-08 2017-11-28 2019-12-19'),('pilot','2018-08-08 2019-11-29 2017-09-07')]
for key,dates in cfg:
    p=base/('rank02b' if key=='C' else 'dpilot_fp64_nr874v')/'pred64.pkl'
    s=pd.read_pickle(p).iloc[:,0]
    for day in dates.split():
        v=s.xs(pd.Timestamp(day),level='datetime').sort_index().sort_values(kind='stable')
        print(json.dumps([key,day,dict(zip(v.index,map(float,v)))]))
