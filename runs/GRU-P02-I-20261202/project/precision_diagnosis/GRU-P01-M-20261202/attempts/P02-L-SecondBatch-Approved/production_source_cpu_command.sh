#!/bin/bash
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 openlibing-DevEnv-446572 'python3 -' <<'PY'
from pathlib import Path
import json,hashlib
root=Path('/workspace/gru_alignment/native_bias.cILeeL/share_native_act_v2.Q4bNbi')
checks={'cell.py':'294add41787b4392c4fcc3dcc7d70aee6d8d6e7cd22def2ea6b330bb6985b380','manifest.json':'73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce'}
rows=[]
for name,expected in checks.items():
 p=root/name;data=p.read_bytes();sha=hashlib.sha256(data).hexdigest()
 assert sha==expected,(name,sha)
 rows.append({'path':str(p),'sha256':sha,'bytes':len(data),'text':data.decode('utf-8')})
print(json.dumps({'status':'SOURCE_ONLY_COMPLETE','files':rows,'model_loaded':False,'binary_loaded':False,'torch_imported':False},ensure_ascii=False))
PY
