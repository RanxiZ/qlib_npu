"""Source-addressed portable builds; never search research directories."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,sysconfig

def build_directory():
    import torch,torch_npu
    root=Path(__file__).resolve().parent
    cann=Path(os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/ascend-toolkit/latest'))
    compiler=shutil.which('bisheng')
    if not compiler:raise RuntimeError('Source the CANN set_env.sh before running qrun (bisheng missing)')
    if not (cann/'asc').is_dir():cann=Path(compiler).resolve().parents[1]
    identity={'torch':torch.__version__,'npu':torch_npu.__version__,'python':sys.version,'abi':torch.compiled_with_cxx11_abi(),'compiler':str(Path(compiler).resolve()),'target':'dav-3510','flags':['-O2','-fno-fast-math','-ffp-contract=off']}
    h=hashlib.sha256(json.dumps(identity,sort_keys=True).encode())
    for f in sorted([*root.glob('ascendc/*'),*root.glob('csrc/*'),Path(__file__)]):h.update(f.name.encode()+f.read_bytes())
    out=Path(os.environ.get('QLIB_TCN_BUILD_CACHE',Path.home()/'.cache/qlib/tcn_v102'))/h.hexdigest()
    return root,cann,compiler,out,identity

def library_path(name):
    root,cann,compiler,out,identity=build_directory()
    import fcntl
    out.mkdir(parents=True,exist_ok=True)
    with (out/'build.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (out/'complete.json').exists():
            import torch,torch_npu
            asc=cann/'asc'
            common=[compiler,*['-I'+str(d) for d in [cann/'include',asc,asc/'include',asc/'include/basic_api',asc/'include/interface']],'-O2','-fno-fast-math','-ffp-contract=off','-std=c++17','-shared','-fPIC','--npu-arch=dav-3510']
            jobs=[('reuse.asc','libv102_reuse_0.so',['-DV102_SCALE=0']),('reuse.asc','libv102_reuse_1.so',['-DV102_SCALE=1']),('k7_dw_zero.asc','libv102_deep_zero.so',['-DV102_EXACT_SCALE']),('k7_d1_zero_group.asc','libv102_d1.so',[]),('conv_db.asc','libv102_db.so',[]),('k7_forward_dx.asc','libv102_k7_forward_dx.so',[])]
            for source,target,flags in jobs:subprocess.run(common+flags+[str(root/'ascendc'/source),'-o',str(out/target),'-lascendcl'],check=True)
            pt=Path(torch.__file__).resolve().parent;nt=Path(torch_npu.__file__).resolve().parent
            includes=[pt/'include',pt/'include/torch/csrc/api/include',nt/'include',cann/'include']
            libs=[out,nt/'lib',pt/'lib']
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2','-shared','-fPIC',f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',*['-I'+str(d) for d in includes],str(root/'csrc/queued_adapter.cpp'),'-o',str(out/'v102_queued.so'),*['-L'+str(d) for d in libs],*['-Wl,-rpath,'+str(d) for d in libs],'-lv102_reuse_1','-lv102_d1','-lv102_deep_zero','-ltorch_npu','-ltorch','-ltorch_cpu','-lc10'],check=True)
            (out/'complete.json').write_text(json.dumps(identity,indent=2))
    return out/name

if __name__=='__main__':print(library_path('.'))
