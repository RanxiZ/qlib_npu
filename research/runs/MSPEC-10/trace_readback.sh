(
set -eu
echo ALSTM_MSPEC10_TRACE_BEGIN
trap 'echo "ALSTM_MSPEC10_TRACE_END status=$?"' EXIT
/usr/bin/python - <<'PY'
import json
from pathlib import Path
roots=[p.parent for p in Path('/tmp').glob('alstm10.*/E_trace.json')
       if (p.parent/'probe.log').exists() and 'RESULT PASS first_batch_only' in (p.parent/'probe.log').read_text()
       and '393acc0061203d83267541bcebd40700c0c97dedf03052553e5532b40126aa1a' in (p.parent/'probe.log').read_text()]
assert len(roots)==1,roots
for arm in ('E','N'):
    events=json.loads((roots[0]/f'{arm}_trace.json').read_text())['traceEvents']
    for e in events:
        a=e.get('args',{}); dims=a.get('Input Dims',[])
        if e.get('name')=='aten::mm' and [192,16000] in dims and [16000,64] in dims:
            ext=a.get('External id')
            names=sorted({k['name'] for k in events if ext is not None and k.get('cat')=='kernel'
                          and k.get('args',{}).get('External id')==ext})
            print('DW',arm,dims,'sequence',a.get('Sequence number'),'external_id',ext,'kernels',names)
    if arm=='N':
        print('NATIVE_KERNELS',sorted({e['name'] for e in events if e.get('cat')=='kernel' and
              any(x in e['name'].lower() for x in ('gru','rnn','gemm','splitk','reduce'))}))
PY
)
