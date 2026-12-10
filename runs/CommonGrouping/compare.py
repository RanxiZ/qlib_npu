import base64,json,struct,math
from pathlib import Path
d=Path(__file__).resolve().parent
a=(d/'a100_return.txt').read_text().splitlines(); n=(d/'npu.log').read_text().splitlines()
assert [l for l in a if l.startswith('panel ')]==[l for l in n if l.startswith('panel ')] and 'exit=0' in a
npu={v['name']:v for v in [json.loads(l[13:]) for l in n if l.startswith('panel_result ')]}
ref={k:struct.unpack('<256d',base64.b85decode(s)) for _,k,s in (l.split() for l in a if l.startswith('reference '))}
pairs=[]
for i in range(0,256,32):
    v=npu['init']['reference']; order=sorted(range(i,i+32),key=v.__getitem__)
    gaps=sorted((v[y]-v[x],x,y) for x,y in zip(order,order[1:]) if v[y]>v[x])
    pairs.extend([gaps[0][1:],gaps[len(gaps)//2][1:]])
def stats(x,y):
    e=[i-j for i,j in zip(x,y)]
    rms=lambda t:math.sqrt(sum(z*z for z in t)/len(t))
    return [rms(e),rms([e[i]-e[j] for i,j in pairs[::2]]),rms([e[i]-e[j] for i,j in pairs[1::2]])]
out={}
for l in a:
    if not l.startswith('scores '):continue
    _,tag,g,ms,reported,eq,data=l.split()
    x=struct.unpack('<256f',base64.b85decode(data));own=stats(x,ref[tag]);assert math.isclose(own[0],float(reported),rel_tol=1e-12)
    out[tag+g]=dict(cross=stats(x,npu[tag]['score']),own=own,ms=float(ms),equiv=float(eq))
print(json.dumps(out,indent=2));(d/'panel.json').write_text(json.dumps(out,indent=2)+'\n')
