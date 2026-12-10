from pathlib import Path
import ast,hashlib,json
r=Path(__file__).resolve().parents[1];m=json.loads((r/'SNAPSHOT_SHA256.json').read_text())
for name,sha in m.items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name
count=0
for p in r.rglob('*.py'):
 if '.git' in p.parts:continue
 try:ast.parse(p.read_bytes(),filename=str(p));count+=1
 except SyntaxError as e:raise SystemExit(str(e))
print('PASS manifest',len(m),'Python AST',count,'no imports/device/training')
