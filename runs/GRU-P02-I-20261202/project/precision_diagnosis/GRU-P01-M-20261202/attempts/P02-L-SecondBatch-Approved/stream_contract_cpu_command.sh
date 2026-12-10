#!/bin/bash
set -eo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 openlibing-DevEnv-446572 '/usr/local/python3.12.13/bin/python3.12 -' <<'READ_ONLY_PY'
from pathlib import Path
import json,hashlib
root=Path('/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu')
files=[]
for rel in ['npu/streams.py','include/torch_npu/csrc/core/npu/NPUStream.h','csrc/core/npu/NPUStream.h','csrc/npu/Stream.cpp','version.py']:
 p=root/rel
 if p.is_file():
  data=p.read_bytes();files.append({'path':str(p),'sha256':hashlib.sha256(data).hexdigest(),'text':data.decode()})
 else:files.append({'path':str(p),'status':'NOT_PRESENT'})
print(json.dumps({'files':files,'torch_imported':False,'model_loaded':False,'device_initialized':False}))

READ_ONLY_PY
