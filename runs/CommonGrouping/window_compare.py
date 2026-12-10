import base64,struct,math,json
from pathlib import Path
d=Path(__file__).resolve().parent
v=next(json.loads(l[13:])['reference'] for l in (d/'npu.log').read_text().splitlines() if l.startswith('panel_result') and '"init"' in l)
pairs=[]
for i in range(0,256,32):
 o=sorted(range(i,i+32),key=v.__getitem__);g=sorted((v[y]-v[x],x,y) for x,y in zip(o,o[1:]) if v[y]>v[x]);pairs.extend([g[0][1:],g[len(g)//2][1:]])
def stats(x,y):
 e=[a-b for a,b in zip(x,y)];r=lambda x:math.sqrt(sum(t*t for t in x)/len(x))
 return [r(e),r([e[i]-e[j] for i,j in pairs[::2]]),r([e[i]-e[j] for i,j in pairs[1::2]])]
raw={}
for side,file in [('a','window_a100.txt'),('n','window_npu.log')]:
 lines=(d/file).read_text().splitlines();assert 'batches 8 14200e68a042be0d57f9a05b55df5fce25145bd93fb00c36967c6c857b2139d8' in lines
 for l in lines:
  if l.startswith('window '):
   _,s,k,ms,g,u,b=l.split();raw[side,s,k]=struct.unpack('<256'+('d' if k=='ref' else 'f'),base64.b85decode(b))
out={}
for s in ('1','8'):
 for k in ('native','group'):
  x=raw['a',s,k];out[s+k]=dict(cross=stats(x,raw['n',s,'native']),own=stats(x,raw['a',s,'ref']))
 out[s+'npu']=stats(raw['n',s,'native'],raw['n',s,'ref']);out[s+'reference']=stats(raw['a',s,'ref'],raw['n',s,'ref'])
print(out);(d/'window_compare.json').write_text(json.dumps(out,indent=2))
