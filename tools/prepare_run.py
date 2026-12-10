"""Prepare a relocated copy only. Never loads a model or starts a device."""
import pathlib,sys,shutil,json,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
mode,dest=sys.argv[1:];dest=pathlib.Path(dest).resolve()
assert mode in ('mspec07','fullcompat')
assert not dest.exists(),'Refuse overwrite'
src=root/'research/runs'/('MSPEC-07' if mode=='mspec07' else 'ALSTM-FullCompatibility-V1/qrun')
dest.mkdir(parents=True)
for name in ['run.py','first_layer.py','identity.py','linked_layer.py','mature_l1_dw.py','l1_input_rna.py']:
 if (src/name).exists():shutil.copyfile(src/name,dest/name)
shutil.copyfile(root/'runtime/seeded.yaml',dest/'seeded.yaml')
p=dest/'run.py';old=p.read_text();new=old.replace("Path('/workspace/alstm_B_five_20261125/seeded.yaml')","Path(__file__).resolve().with_name('seeded.yaml')");assert old!=new;p.write_text(new)
if mode=='fullcompat':shutil.copytree(root/'runtime/release',dest/'release')
launch='''#!/usr/bin/env bash
set -eo pipefail
test "${MODEL_DEVICE_QUEUE_OWNER:-}" = ALSTM
cd "$(dirname "$0")"
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
'''+f'export PYTHONPATH="{root}/runtime${{PYTHONPATH:+:$PYTHONPATH}}"\n'+'''test ! -e once
mkdir once
exec /usr/bin/time -f '%e' -o seconds /usr/local/python3.12.13/bin/python3.12 -u run.py >qrun.log 2>&1
'''
(dest/'launch.sh').write_text(launch)
(dest/'RELOCATION.json').write_text(json.dumps({'mode':mode,'original_source':str(src),'change':'configuration location and launcher PYTHONPATH only; numerical source unchanged','device_tested':False,'authorization':'new explicit FIFO/task authorization required'},indent=2)+'\n')
(dest/'source.sha256').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in sorted(dest.iterdir()) if f.is_file() and f.name!='source.sha256')+'\n')
print(dest)
