(
set -eu
echo '===== A100_COPY_BEGIN: ALSTM_A0_RECOVERY ====='
trap 'echo "status=$? ===== A100_COPY_END: ALSTM_A0_RECOVERY ====="' EXIT
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"
test "$CUDA_VISIBLE_DEVICES" = GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
cd /home/h60072769; /usr/bin/python3 -Bu - <<'PY'
import os,sys,json,hashlib,pickle,datetime,shutil,math,collections
from pathlib import Path
from urllib.parse import urlparse,unquote
import pandas as pd,torch,qlib
from qlib.cli import run as cli
from qlib.contrib.model import pytorch_alstm_ts as mod
from qlib.contrib.evaluate import risk_analysis
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=Path('/home/h60072769/qlib/examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml');yaml=cli.YAML(typ='safe',pure=True); orig=yaml.load(cli.render_template(str(cfg)))
print('CURRENT',sys.executable,[(str(p),h(p)) for p in (shutil.which('qrun'),cli.__file__,mod.__file__,cfg)],torch.__version__,torch.backends.cudnn.version(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,{k:os.getenv(k) for k in ('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','NVIDIA_TF32_OVERRIDE')})
rep=Path('/home/h60072769/alstm_phase2_evidence/C-Pilot/replication01');print('REPEAT', 'settled' if (rep/'run01/result.json').is_file() else 'submitted/unsettled' if (rep/'submitted').exists() else 'no submission marker here')
class Plain(pickle.Unpickler):
    def find_class(self,m,n):
        if m=='datetime' and n in ('date','datetime'):return getattr(datetime,n)
        raise ValueError('non-plain config')
roots=[Path('/home/h60072769'),Path('/root'),Path('/tmp'),Path('/workspace'),Path('/home/mlruns')]; uri=urlparse(os.getenv('MLFLOW_TRACKING_URI',''))
if uri.path and uri.scheme in ('','file'):roots.append(Path(unquote(uri.path)).resolve())
allowed={os.getuid(),cfg.stat().st_uid,0}; seen=set(); counts=collections.Counter(); errors=[]
def handle(d):
    get=lambda k:(d/k).read_text().strip() if (d/k).is_file() else ''
    desc=' '.join(get(k) for k in ('params/model.class','params/dataset.kwargs.handler.class','params/cmd-sys.argv')).lower()
    if 'alstm' not in desc or 'alpha158' not in desc:return
    argv=get('params/cmd-sys.argv');seed=get('params/model.kwargs.seed');counts['ALSTM158']+=1
    if seed not in ('','None','null'):counts['explicit_seed']+=1;return
    art=d/'artifacts';meta=yaml.load(get('meta.yaml')); print('FOUND',d,meta.get('status'),meta.get('start_time'),argv)
    if meta.get('status')!=3:return
    try:
        with (art/'config').open('rb') as f:c=Plain(f).load()
    except Exception as e:c={};print('CONFIG_UNAVAILABLE',type(e).__name__)
    diff=[k for k in sorted(set(orig)|set(c)) if c.get(k)!=orig.get(k)];print('CONFIG_DIFF',diff,'TASK_MATCH',c.get('task')==orig.get('task'),'SEED',get('params/model.kwargs.seed') or '(absent)', 'HOST',get('tags/hostname'),'PATCH_FILES',[(k,(art/k).stat().st_size) for k in ('code_diff.txt','code_cached.txt') if (art/k).is_file()])
    report=art/'portfolio_analysis/report_normal_1day.pkl'
    if not all(p.stat().st_uid in allowed and not (p.stat().st_mode&2 and not p.stat().st_mode&0o1000) for p in (report.resolve(),*report.resolve().parents)):print('CHECK_OWNER',report);return
    vals={p.name:p.read_text().split()[1] for p in (d/'metrics').iterdir() if p.is_file() and len(p.read_text().splitlines())==1}
    vals.update({'1day.benchmark.'+k:repr(float(v)) for k,v in risk_analysis(pd.read_pickle(report).bench,freq='1day').risk.items()});print('REC',d.name,len(vals),json.dumps(vals,sort_keys=True),'artifacts',[k for k in ('params.pkl','pred.pkl','label.pkl','sig_analysis/ric.pkl') if (art/k).is_file()])
for root in roots:
    if not root.is_dir():continue
    for path,dirs,files in os.walk(root,onerror=lambda e:errors.append(str(e))):
        d=Path(path);dirs[:]=[n for n in dirs if n not in ('.git','.cache','.venv','site-packages','node_modules','artifacts','qlib_data')]
        if 'meta.yaml' not in files or not (d/'params').is_dir() or d.resolve() in seen:continue
        seen.add(d.resolve());dirs.clear()
        try:handle(d)
        except Exception as e:print('INCOMPLETE',d,type(e).__name__,str(e)[:200])
print('SCAN',len(seen),dict(counts),'read_errors',len(errors),errors[:2],'tracking_scheme',uri.scheme or 'local/default')
PY
)
