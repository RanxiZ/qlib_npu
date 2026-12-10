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
import statistics, re
def decode(data,typ):return struct.unpack('<256'+typ,base64.b85decode(data))
a=(d/'combo_a100.txt').read_text().splitlines(); n=(d/'combo_npu.log').read_text().splitlines()
batch='batches 8 14200e68a042be0d57f9a05b55df5fce25145bd93fb00c36967c6c857b2139d8'
assert batch in a and batch in n and 'exit=0' in a
nc={};nd={};times={}
for l in n:
 s=l.split()
 if not s:continue
 if s[0]=='cpu_readout':nc[s[1]]=decode(s[2],'d')
 if s[:2]==['window','8']:nd[s[2]]=decode(s[-1],'d' if s[2]=='ref' else 'f')
 if s[0]=='time_ms':times.setdefault(s[2],[]).append(float(s[3]))
out={}
for l in a:
 if not l.startswith('arm '):continue
 g,w,t,x,h=re.fullmatch(r'arm ([01]) ([01]) (\[.*?\]) (\S+) (\S+)',l).groups()
 h=decode(h,'d'); x=decode(x,'f'); k='native+wb' if w=='1' else 'native'; t=json.loads(t); assert len(t)==len(times[k])==6
 out[g+w]=dict(device=stats(x,nd[k]),trained=stats(h,nc[k]),a100_vs_ref=stats(h,nc['ref']),npu_vs_ref=stats(nc[k],nc['ref']),a100_device_vs_ref=stats(x,nc['ref']),npu_device_vs_ref=stats(nd[k],nc['ref']),ms=statistics.median(t),npu_ms=statistics.median(times[k]))
assert len(out)==4
(d/'combo_compare.json').write_text(json.dumps(out,indent=2))
for k,z in out.items(): print(k,{n:[round(a*1e8,3) for a in v] if isinstance(v,list) else round(v,3) for n,v in z.items()})
